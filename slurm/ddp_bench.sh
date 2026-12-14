#!/bin/bash
#SBATCH --job-name=ddp-bench
#SBATCH --partition=h100
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=ddp-bench-%j.out

# Time DDP training. It uses the same 300 steps and the same arithmetic as scaling_bench.sh (median
# seconds per step after step 30), so the numbers can be set beside the DataParallel ones.
# One job trains twice on the same node: cudnn.benchmark on (as the code ships), then off.
#   2 H100 :  sbatch ddp_bench.sh                                             (total batch 16)
#   2 L40S :  sbatch --partition=l40s --gres=gpu:l40s:2 ddp_bench.sh          (total batch 12)
# It runs the PATCHED copy of the code (CODE). BATCH is the TOTAL batch over all GPUs.
# Each process starts its own data loader workers, so 2 GPUs use twice as many as one process does.
CODE=${CODE:-$HOME/fast-ddpm-ddp}
STEPS=${STEPS:-300}
SETTINGS=${SETTINGS:-"on off"}     # cudnn.benchmark settings to time
OUT=$SLURM_SUBMIT_DIR
EXP=$HOME/carc-scratch/fastddpm-exp

source ~/.bashrc
conda activate fastddpm
cd "$CODE" || exit 1
grep -q DistributedSampler runners/diffusion.py || { echo "ERROR: $CODE does not have patch 0002"; exit 1; }

NGPU=$(($(nvidia-smi -L | wc -l)))
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | grep -oE 'L40S|H100|A100' | head -1)
GPU=${GPU:-GPU}
if [ -z "$BATCH" ]; then
  if [ "$GPU" = "L40S" ]; then BATCH=12; else BATCH=16; fi
fi
[ $((BATCH % NGPU)) -eq 0 ] || { echo "ERROR: total batch $BATCH does not divide over $NGPU GPUs"; exit 1; }
TAG=ddp_${GPU}_${NGPU}gpu_bs${BATCH}

mkdir -p "$EXP/logs"
# scratch must accept writes (each run ends by saving a 1.7 GB checkpoint, deleted right after)
dd if=/dev/zero of="$EXP/.quota_probe" bs=1M count=100 2>/dev/null && rm -f "$EXP/.quota_probe" || { rm -f "$EXP/.quota_probe"; echo "ERROR: cannot write to scratch (quota?)"; exit 1; }

CFG=bench_${TAG}.yml
sed "/^training:/,/^sampling:/ s/batch_size: .*/batch_size: ${BATCH}/; /^training:/,/^sampling:/ s/snapshot_freq: .*/snapshot_freq: 100000000/" configs/ldfd_train_smoke.yml > configs/$CFG

# the "off" run needs one changed line, made in a temporary copy that is removed when the job ends
NOBENCH=fast_ddpm_main_nobench_${SLURM_JOB_ID}.py
SMI=
stop_monitor() { [ -n "$SMI" ] && { kill $SMI 2>/dev/null; wait $SMI 2>/dev/null; }; SMI=; }
trap 'stop_monitor; rm -f "$CODE/$NOBENCH"' EXIT
sed 's/cudnn.benchmark = True/cudnn.benchmark = False/' fast_ddpm_main.py > $NOBENCH
grep -q "cudnn.benchmark = False" $NOBENCH || { echo "ERROR: could not switch cudnn.benchmark off"; exit 1; }

echo "=== job $SLURM_JOB_ID | node $(hostname) | $NGPU x $GPU | total batch $BATCH ($((BATCH / NGPU)) per GPU) | $STEPS steps ==="
nvidia-smi topo -m

FAILED=0
for BENCH in $SETTINGS; do
  case $BENCH in
    on)  MAIN=fast_ddpm_main.py ;;
    off) MAIN=$NOBENCH ;;
    *)   echo "ERROR: SETTINGS may only contain on and off"; exit 1 ;;
  esac
  DOC=bench_${TAG}_${BENCH}_${SLURM_JOB_ID}
  RUN=$EXP/logs/$DOC
  TLOG=$OUT/ddp-bench-${SLURM_JOB_ID}-${BENCH}.train.log
  MEM=$OUT/ddp_bench_mem_${SLURM_JOB_ID}_${BENCH}.csv
  echo "== cudnn.benchmark $BENCH =="

  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 500 > "$MEM" &
  SMI=$!
  torchrun --standalone --nproc_per_node=$NGPU $MAIN --config $CFG --dataset LDFDCT \
    --exp "$EXP" --doc $DOC --scheduler_type uniform --timesteps 10 \
    --max_steps $STEPS --no_first_ckpt > "$TLOG" 2>&1
  RC=$?
  stop_monitor

  python - "$RUN/stdout.txt" "$TLOG" "$MEM" "$RC" "$STEPS" "$BATCH" "$NGPU" "$GPU" "$BENCH" <<'PY' || { FAILED=1; echo "End of $TLOG:"; tail -30 "$TLOG"; }
import collections, datetime, os, re, statistics, sys

log, tlog, mem, rc, steps, batch, ngpu, gpu, bench = sys.argv[1:]
txt = open(log).read() if os.path.exists(log) else ""
err = open(tlog).read() if os.path.exists(tlog) else ""
rows = re.findall(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) - step: (\d+), loss", txt)
t = [(int(s), datetime.datetime.strptime(ts.replace(",", "."), "%Y-%m-%d %H:%M:%S.%f")) for ts, s in rows]
dts = [(t[i][1] - t[i - 1][1]).total_seconds() for i in range(1, len(t)) if t[i][0] >= 30]   # skip warm-up
med = statistics.median(dts) if dts else None

samples = collections.defaultdict(list)          # per GPU: (memory MiB, utilization %)
for line in open(mem):
    p = [x.strip() for x in line.split(",")]
    if len(p) == 3 and p[1].isdigit() and p[2].isdigit():
        samples[p[0]].append((int(p[1]), int(p[2])))


def per_gpu(pick):
    return ",".join(f"{g}:{pick(v):g}" for g, v in sorted(samples.items()))


def loaded(v):                                   # samples taken while the model was on the card
    return [s for s in v if s[0] >= 5000] or v


ok = rc == "0" and len(t) == int(steps) and med is not None
status = "OK" if ok else ("OOM" if "OutOfMemoryError" in err + txt else "ERROR")
print(f"RESULT cards={ngpu}x{gpu} total_batch={batch} benchmark={bench} status={status} steps_logged={len(t)} "
      f"s_per_step={'n/a' if med is None else f'{med:.3f}'} "
      f"images_per_s={'n/a' if med is None else f'{int(batch) / med:.1f}'} "
      f"typical_mem_MiB={per_gpu(lambda v: round(statistics.median(m for m, u in loaded(v))))} "
      f"peak_mem_MiB={per_gpu(lambda v: max(m for m, u in v))} "
      f"median_util_pct={per_gpu(lambda v: statistics.median(u for m, u in loaded(v)))}")
sys.exit(0 if ok else 1)
PY
  # the run saves a final checkpoint (--max_steps); it is not needed
  rm -f "$RUN"/ckpt*.pth
done
exit $FAILED

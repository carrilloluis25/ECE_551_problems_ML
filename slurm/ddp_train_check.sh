#!/bin/bash
#SBATCH --job-name=ddp-train-check
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=ddp-train-%j.out

# First DDP TRAINING test on 2 GPUs: train a little, stop, resume, then inspect what was saved.
#   sbatch ddp_train_check.sh
# It runs the PATCHED copy of the code (CODE). Every job uses a new run name, so no old run is overwritten.
CODE=${CODE:-$HOME/fast-ddpm-ddp}
BATCH=${BATCH:-12}        # TOTAL batch: 6 images on each of the 2 GPUs
FIRST=${FIRST:-100}       # stop here ...
SECOND=${SECOND:-150}     # ... then resume up to here
OUT=$SLURM_SUBMIT_DIR
EXP=$HOME/carc-scratch/fastddpm-exp
DOC=ddp_check_${SLURM_JOB_ID}
RUN=$EXP/logs/$DOC
TLOG=$OUT/ddp-train-${SLURM_JOB_ID}.train.log

source ~/.bashrc
conda activate fastddpm
cd "$CODE" || exit 1
grep -q DistributedSampler runners/diffusion.py || { echo "ERROR: $CODE does not have patch 0002"; exit 1; }
mkdir -p "$EXP/logs"
# fail early if scratch refuses writes (each checkpoint is 1.7 GB)
dd if=/dev/zero of="$EXP/.quota_probe" bs=1M count=100 2>/dev/null && rm -f "$EXP/.quota_probe" || { rm -f "$EXP/.quota_probe"; echo "ERROR: cannot write to scratch (quota?)"; exit 1; }

CFG=ddp_check.yml         # batch as above, no regular saves, the baseline's learning rate
sed "/^training:/,/^sampling:/ s/batch_size: .*/batch_size: ${BATCH}/; /^training:/,/^sampling:/ s/snapshot_freq: .*/snapshot_freq: 100000000/; /^optim:/,\$ s/^\( *lr:\) .*/\1 0.00002/" configs/ldfd_train_smoke.yml > configs/$CFG

echo "job $SLURM_JOB_ID | node $(hostname) | code $CODE | run name $DOC"
nvidia-smi -L
grep -E "batch_size|snapshot_freq| lr:" configs/$CFG

nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > "$OUT/ddp_mem_${SLURM_JOB_ID}.csv" &
SMI=$!
stop_monitor() { kill $SMI 2>/dev/null; wait $SMI 2>/dev/null; }
train() {
  torchrun --standalone --nproc_per_node=2 fast_ddpm_main.py --config $CFG --dataset LDFDCT \
    --exp "$EXP" --doc $DOC --scheduler_type uniform --timesteps 10 --no_first_ckpt "$@" >> "$TLOG" 2>&1
}
stop_on_error() { stop_monitor; echo "ERROR: $1 failed. End of $TLOG:"; tail -40 "$TLOG"; exit 1; }

echo "== part 1: new DDP run, up to step $FIRST =="
train --max_steps $FIRST || stop_on_error "the first run"
echo "== part 2: resume it, up to step $SECOND =="
train --max_steps $SECOND --resume_training || stop_on_error "resuming"
stop_monitor

echo "== GPU memory used (peak seen) =="
awk -F', *' '$2+0 > peak[$1] {peak[$1] = $2+0} END {for (g in peak) print "  GPU " g ": " peak[g] " MiB"}' "$OUT/ddp_mem_${SLURM_JOB_ID}.csv" | sort

echo "== what was saved =="
python ~/ECE_551_problems_ML/scripts/check_ddp_checkpoint.py "$RUN" $FIRST $SECOND
RC=$?
python ~/ECE_551_problems_ML/scripts/plot_loss.py "$RUN/stdout.txt" 20 "$OUT/ddp_loss_${SLURM_JOB_ID}.png" >/dev/null 2>&1 && echo "loss curve: $OUT/ddp_loss_${SLURM_JOB_ID}.png" || echo "(loss plot skipped)"
echo "run folder: $RUN"
exit $RC

#!/bin/bash
#SBATCH --job-name=ddp-train
#SBATCH --partition=h100
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=ddp-run-%j.out

# Fast-DDPM LDFDCT training with DDP on 2 H100, set up to be compared with the 1-GPU baseline
# (baseline_train.sh): the same TOTAL batch of 16, lr 2e-5, 10 uniform time steps, a checkpoint every
# 25,000 steps. Only the way the work is spread over GPUs differs.
#   sbatch ddp_train.sh                   # train to step 25,000
#   TOTAL=100000 sbatch ddp_train.sh      # later: continue the same run to step 100,000
# Set variables in the shell, not with --export (which holds jobs on the h100 partition).
# If <DOC> already has a checkpoint the run resumes from it; otherwise it starts fresh.
# It runs the PATCHED copy of the code (CODE).
CODE=${CODE:-$HOME/fast-ddpm-ddp}
TOTAL=${TOTAL:-25000}
DOC=${DOC:-ddp_bs16_lr2e-5}
BASE=${BASE:-baseline_bs16_lr2e-5}     # the 1-GPU run to compare the loss with
EXP=$HOME/carc-scratch/fastddpm-exp
LOGDIR=$EXP/logs/$DOC
OUT=$SLURM_SUBMIT_DIR
TLOG=$OUT/ddp-run-${SLURM_JOB_ID}.train.log
CFG=ddp_bs16_lr2e-5.yml

source ~/.bashrc
conda activate fastddpm
cd "$CODE" || exit 1
grep -q DistributedSampler runners/diffusion.py || { echo "ERROR: $CODE does not have patch 0002"; exit 1; }
grep -q max_steps fast_ddpm_main.py || { echo "ERROR: $CODE does not have patch 0001"; exit 1; }
NGPU=$(($(nvidia-smi -L | wc -l)))
[ $((16 % NGPU)) -eq 0 ] || { echo "ERROR: the total batch of 16 does not divide over $NGPU GPUs"; exit 1; }

mkdir -p "$EXP/logs"
# scratch must accept writes (each checkpoint is 1.7 GB)
dd if=/dev/zero of="$EXP/.quota_probe" bs=1M count=100 2>/dev/null && rm -f "$EXP/.quota_probe" || { rm -f "$EXP/.quota_probe"; echo "ERROR: cannot write to scratch (quota?)"; exit 1; }

# the same edits of the same config as the baseline. 0.00002, not 2e-5: PyYAML reads 2e-5 as a string
sed "/^training:/,/^sampling:/ s/batch_size: .*/batch_size: 16/; /^training:/,/^sampling:/ s/snapshot_freq: .*/snapshot_freq: 25000/; /^optim:/,\$ s/^\( *lr:\) .*/\1 0.00002/" configs/ldfd_train_smoke.yml > configs/$CFG

step_of() { python -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)[3])" "$LOGDIR/ckpt.pth"; }

RESUME=""
START=0
if [ -e "$LOGDIR/ckpt.pth" ]; then
  START=$(step_of) || { echo "ERROR: cannot read $LOGDIR/ckpt.pth"; exit 1; }
  RESUME="--resume_training"
elif [ -e "$LOGDIR" ]; then
  # a fresh start would silently delete this folder, so stop and let a person decide
  echo "ERROR: $LOGDIR exists but has no checkpoint. Remove it yourself, or set DOC to a new name."
  exit 1
fi
if [ "$START" -ge "$TOTAL" ]; then echo "already at step $START >= $TOTAL, nothing to do"; exit 0; fi

echo "=== job $SLURM_JOB_ID | node $(hostname) | $NGPU GPUs | total batch 16 ($((16 / NGPU)) per GPU) ==="
echo "=== run $DOC | step $START -> $TOTAL | ${RESUME:-fresh start} | log $TLOG ==="
nvidia-smi -L
grep -nE "^training:|^optim:|batch_size|snapshot_freq| lr:" configs/$CFG

torchrun --standalone --nproc_per_node=$NGPU fast_ddpm_main.py \
  --config $CFG --dataset LDFDCT \
  --exp "$EXP" --doc $DOC \
  --scheduler_type uniform --timesteps 10 \
  --max_steps $TOTAL --no_first_ckpt $RESUME > "$TLOG" 2>&1
RC=$?

# the run only counts as done if the checkpoint really reached TOTAL
if [ "$RC" -eq 0 ]; then
  END=$(step_of 2>/dev/null)
  [ "${END:-0}" -ge "$TOTAL" ] || { echo "ERROR: ckpt.pth is at step ${END:-unreadable}, short of $TOTAL"; RC=1; }
fi
if [ "$RC" -ne 0 ]; then echo "End of $TLOG:"; tail -40 "$TLOG"; fi

echo "=== exit code $RC | $(grep 'step:' "$LOGDIR/stdout.txt" 2>/dev/null | tail -1) ==="
ls -lh "$LOGDIR" | tail -n +2
if [ -e "$EXP/logs/$BASE/stdout.txt" ]; then
  echo "=== average loss, 1-GPU baseline against this run ==="
  python ~/ECE_551_problems_ML/scripts/compare_loss.py "$EXP/logs/$BASE/stdout.txt" "$LOGDIR/stdout.txt" "$OUT/ddp_vs_baseline_loss_${SLURM_JOB_ID}.png"
else
  echo "(no baseline log at $EXP/logs/$BASE/stdout.txt, so no loss comparison)"
fi
exit $RC

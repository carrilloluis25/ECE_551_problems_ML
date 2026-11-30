#!/bin/bash
#SBATCH --job-name=fastddpm-pinfer
#SBATCH --partition=l40s
#SBATCH --nodes=1                    # one machine ...
#SBATCH --gres=gpu:l40s:2            # ... with 2 GPUs. THIS LINE ALLOCATES THE GPUs.
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=fastddpm-pinfer-%j.out
#SBATCH --error=fastddpm-pinfer-%j.err

# Multi-GPU inference on the cluster: torchrun starts one process per allocated GPU, each process denoises
# its own share of the test images (scripts/parallel_infer.py), then the shares are merged and checked.
#
# Choose the number of GPUs by overriding --gres (the defaults above ask for 2 L40S):
#   1 L40S : sbatch --gres=gpu:l40s:1 infer_multi_gpu.sh
#   2 L40S : sbatch infer_multi_gpu.sh
#   3 L40S : sbatch --gres=gpu:l40s:3 infer_multi_gpu.sh
#   1 H100 : sbatch --partition=h100 --gres=gpu:h100:1 infer_multi_gpu.sh
#   2 H100 : sbatch --partition=h100 --gres=gpu:h100:2 infer_multi_gpu.sh
# Per-user caps: 3 L40S, 2 H100.
#
# Settings go through the shell, not --export (which holds jobs on the h100 partition):
#   STRIDE=10 (default: every 10th slice, about 355 images)   STRIDE=1 for the full 3,501-image test set
#   BATCH=8   images per GPU per model call                   TIMESTEPS=10
#   LIMIT=0   set e.g. LIMIT=32 for a quick first check
#   REF=<folder of a finished 1-GPU run>  to print speed-up, efficiency and the quality check
STRIDE=${STRIDE:-10}
BATCH=${BATCH:-8}
TIMESTEPS=${TIMESTEPS:-10}
LIMIT=${LIMIT:-0}
REF=${REF:-}
CKPT=${CKPT:-$HOME/carc-scratch/fastddpm-exp/logs/ldfdct_smoke_test/ckpt_1.pth}   # the authors' checkpoint
DATA=${DATA:-$HOME/carc-scratch/fastddpm-data/data/LD_FD_CT_test}
OUT=$SLURM_SUBMIT_DIR
T0=$(date +%s)
# the script changes folder below, so a relative REF means "relative to where you ran sbatch"
if [ -n "$REF" ]; then
  case "$REF" in /*) ;; *) REF="$OUT/$REF" ;; esac
  [ -f "$REF/summary.json" ] || { echo "ERROR: REF has no summary.json (not a finished run): $REF"; exit 1; }
fi

source ~/.bashrc
conda activate fastddpm
cd ~/ECE_551_problems_ML/fast-ddpm

[ -f "$CKPT" ] || { echo "ERROR: checkpoint not found: $CKPT"; exit 1; }
[ -d "$DATA" ] || { echo "ERROR: image folder not found: $DATA"; exit 1; }

NGPU=$(nvidia-smi -L | wc -l)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | grep -oE 'L40S|H100|A100' | head -1)
RUN=$OUT/pinfer_${GPU:-GPU}_${NGPU}gpu_s${STRIDE}_${SLURM_JOB_ID}

echo "================ what Slurm allocated to job $SLURM_JOB_ID ================"
echo "nodes: ${SLURM_JOB_NUM_NODES}  (${SLURM_JOB_NODELIST})   this node: $(hostname)"
echo "GPUs this job can see: $NGPU   CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}   CPUs: $(nproc)"
nvidia-smi -L
echo "--- how the GPUs are connected ---"
nvidia-smi topo -m
echo "==========================================================================="
echo "launching $NGPU process(es), one per GPU | stride $STRIDE | batch $BATCH per GPU | $TIMESTEPS steps"

torchrun --standalone --nproc_per_node=$NGPU ../scripts/parallel_infer.py \
  --config configs/ldfd_linear.yml --ckpt "$CKPT" --data "$DATA" --out "$RUN" \
  --stride $STRIDE --limit $LIMIT --batch $BATCH --timesteps $TIMESTEPS
RC=$?
[ "$RC" -eq 0 ] || { echo "ERROR: torchrun exited with $RC (a rank failed); see the .err file"; exit 1; }

python ../scripts/parallel_infer.py --merge "$RUN" ${REF:+--ref "$REF"} || exit 1
echo "whole job so far, start-up included: $(( $(date +%s) - T0 )) s"
echo "results in: $RUN"

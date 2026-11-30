#!/bin/bash
#SBATCH --job-name=ddp-grad-check
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G                 # the script keeps several copies of the gradient in main memory
#SBATCH --time=00:15:00
#SBATCH --output=ddp-grad-%j.out  # errors go to this file too

# GPU check 1: compare the real model's gradient on 1 GPU and with DDP on 2 GPUs.
#   sbatch ddp_grad_check.sh
# It runs the PATCHED copy of the code (CODE), not the folder your other jobs use.
CODE=${CODE:-$HOME/fast-ddpm-ddp}
BATCH=${BATCH:-8}

source ~/.bashrc
conda activate fastddpm
cd "$CODE" || exit 1
grep -q DistributedSampler runners/diffusion.py || { echo "ERROR: $CODE does not have patch 0002"; exit 1; }
echo "job $SLURM_JOB_ID | node $(hostname) | code $CODE"
nvidia-smi -L
torchrun --standalone --nproc_per_node=2 ~/ECE_551_problems_ML/scripts/ddp_grad_check_fastddpm.py --batch "$BATCH"

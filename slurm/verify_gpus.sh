#!/bin/bash
#SBATCH --job-name=verify-gpus
#SBATCH --partition=l40s             # the GROUP of nodes to choose from
#SBATCH --nodes=1                    # one node (computer) from that group
#SBATCH --gres=gpu:l40s:2            # 2 GPUs on that node. THIS LINE ALLOCATES THE GPUs.
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=verify-gpus-%j.out  # errors go to this file too

# 2 GPUs:  sbatch verify_gpus.sh
# 1 GPU:   sbatch --gres=gpu:l40s:1 verify_gpus.sh

echo "== 1. what Slurm gave job $SLURM_JOB_ID =="
echo "partition I asked for     : $SLURM_JOB_PARTITION"
echo "nodes in that partition   : $(sinfo -h -p "$SLURM_JOB_PARTITION" -o '%N' | paste -sd, -)"
echo "node(s) Slurm gave my job : $SLURM_JOB_NODELIST  (count: $SLURM_JOB_NUM_NODES)"
echo "this script is running on : $(hostname)"
echo "CUDA_VISIBLE_DEVICES      : $CUDA_VISIBLE_DEVICES"

echo "== 2. GPUs this job can see =="
nvidia-smi -L

source ~/.bashrc
conda activate fastddpm
NGPU=$(nvidia-smi -L | wc -l)

echo "== 3. which GPU each process uses ($NGPU process(es) started) =="
torchrun --standalone --nproc_per_node=$NGPU ~/ECE_551_problems_ML/scripts/verify_gpus.py

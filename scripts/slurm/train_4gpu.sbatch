#!/bin/bash -l
#SBATCH --account=aip-rjliao
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --time=24:00:00
#SBATCH --job-name=train4
#SBATCH --output=logs/%x-%j.out
# Train a pose head on one full 4xL40S node with torchrun (one process per GPU, DDP-style gradient averaging).
# Global batch = 4 x train.frames_per_step; data.num_workers is per GPU (the node has 64 cores).
# Submit from the repo root (--name is required):
#   sbatch scripts/slurm/train_4gpu.sbatch configs/kitti_flow.yaml --name NAME [--resume runs/NAME/last.pt] [key=value ...]
set -euo pipefail
source scripts/slurm/env.sh
CONFIG=${1:?usage: sbatch scripts/slurm/train_4gpu.sbatch <config> --name NAME [args...]}; shift
NGPU=${NGPU:-4}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export OMP_NUM_THREADS=1
torchrun --standalone --nproc_per_node=$NGPU scripts/train.py --config "$CONFIG" "$@" \
    wandb.tags="[slurm-$SLURM_JOB_ID,${NGPU}gpu]"

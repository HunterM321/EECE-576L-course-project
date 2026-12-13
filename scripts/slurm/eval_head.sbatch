#!/bin/bash -l
#SBATCH --account=aip-rjliao
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --job-name=eval_head
#SBATCH --output=logs/%x-%j.out
# Evaluate a trained pose head (flow / Gaussian) on the test split, with the exact reverse-ODE NLL and the
# pose samples saved. Usage (from the repo root):
#   sbatch scripts/slurm/eval_head.sbatch runs/<name>/best.pt [tag] [key=value ...]
# Results: runs/<name>/eval/<tag>.npz and <tag>_metrics.json
set -euo pipefail
source scripts/slurm/env.sh
CKPT=${1:?usage: sbatch scripts/slurm/eval_head.sbatch <ckpt> [tag] [overrides...]}; shift
TAG=${1:-$(basename "$CKPT" .pt)_test}; [ $# -gt 0 ] && shift
python scripts/evaluate.py --ckpt "$CKPT" --split test --tag "$TAG" --save-samples \
  data.num_workers=$SLURM_CPUS_PER_TASK eval.exact_nll=true "$@"

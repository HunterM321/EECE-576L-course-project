#!/bin/bash -l
#SBATCH --account=aip-rjliao
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=5:00:00
#SBATCH --job-name=ablate_kn
#SBATCH --output=logs/%x-%j.out
# Inference-only ablation of the number of Euler steps K and samples N for a trained flow head, on a prefix of
# the test split (no retraining, no exact NLL). Usage (from the repo root):
#   sbatch scripts/slurm/ablate_kn.sbatch runs/<name> [stem=best] [max_test=2000]
# Results: runs/<name>/eval/abl_K<K>_N<N>_metrics.json, plus wall-clock seconds in abl_timing.tsv
set -euo pipefail
source scripts/slurm/env.sh
RUN=${1:?usage: sbatch scripts/slurm/ablate_kn.sbatch runs/<name> [stem] [max_test]}
STEM=${2:-best}
MAXT=${3:-2000}
# K:N, default (10:64) first. N=1 is left out: the leave-one-out KDE needs N>=2. Single-draw accuracy is
# computed instead by scoring each saved sample of the full test evaluation on its own.
CONFIGS="10:64 1:64 2:64 5:64 20:64 10:4 10:16 10:128"
mkdir -p "$RUN/eval"
for kn in $CONFIGS; do
  K=${kn%%:*}; N=${kn##*:}
  TAG=abl_K${K}_N${N}
  t0=$(date +%s)
  if python scripts/evaluate.py --ckpt "$RUN/$STEM.pt" --split test --tag "$TAG" \
      data.num_workers=$SLURM_CPUS_PER_TASK data.max_test_frames=$MAXT \
      inference.steps=$K eval.n_samples=$N eval.exact_nll=false; then
    printf "%s\t%s\t%s\t%s\n" "$K" "$N" "$MAXT" "$(( $(date +%s) - t0 ))" >> "$RUN/eval/abl_timing.tsv"
  else
    echo "FAILED K=$K N=$N" >&2
  fi
done

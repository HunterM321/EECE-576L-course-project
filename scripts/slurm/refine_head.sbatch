#!/bin/bash -l
#SBATCH --account=aip-rjliao
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --job-name=refine_head
#SBATCH --output=logs/%x-%j.out
# Refine a flow head's test poses with CoFiI2P matches (gate chosen on val). Usage (from the repo root):
#   sbatch scripts/slurm/refine_head.sbatch runs/<name> [ckpt-stem=best] [max-test-frames] [max-val-frames=1000]
# Needs runs/<name>/eval/<stem>_test.npz (from eval_head.sbatch). Writes matches_{test,val}.npz under
# results/baselines/cofii2p_pnp/<dataset>/, runs/<name>/eval/<stem>_val.npz and <stem>_test_refined.*
set -euo pipefail
source scripts/slurm/env.sh
RUN=${1:?usage: sbatch scripts/slurm/refine_head.sbatch runs/<name> [stem] [max_test] [max_val]}
STEM=${2:-best}; MAXT=${3:-}; MAXV=${4:-1000}
NW=data.num_workers=$SLURM_CPUS_PER_TASK
DS=$(python -c "import yaml;print(yaml.safe_load(open('$RUN/config.yaml'))['data']['dataset'])")
MOUT=results/baselines/cofii2p_pnp/$DS
python scripts/dump_matches.py --config $RUN/config.yaml --split test ${MAXT:+--max-frames $MAXT} $NW
python scripts/dump_matches.py --config $RUN/config.yaml --split val --max-frames $MAXV $NW
python scripts/evaluate.py --ckpt $RUN/$STEM.pt --split val --tag ${STEM}_val $NW data.max_val_frames=$MAXV
python scripts/refine_eval.py --flow-test $RUN/eval/${STEM}_test.npz --matches-test $MOUT/matches_test.npz \
  --flow-val $RUN/eval/${STEM}_val.npz --matches-val $MOUT/matches_val.npz

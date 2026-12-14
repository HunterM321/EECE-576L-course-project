# I2P-Flow: Riemannian Flow Matching for Camera Localization in LiDAR Maps

EECE 576L (Fall 2026, UBC) course project by Hunter Ma.

I2P-Flow replaces PnP-RANSAC on a frozen [CoFiI2P](https://github.com/WHU-USI3DV/CoFiI2P) backbone with a conditional
Riemannian flow-matching head on SO(3) x R^3. The head samples camera poses by integrating a learned flow from random
poses. At every step it re-projects the LiDAR points with the current pose and reads the image features where they
land. An optional match-gated refinement polishes the flow estimate with CoFiI2P's 2D-3D matches; whether to use it
is decided on the validation set.

## Results (6-DoF, test sets)

Same backbone, data and evaluator for every row. Acc: RRE < 5° and RTE < 2 m; RR: RRE < 10° and RTE < 5 m.
RRE is the sum of absolute Euler angles (I2P convention). Errors are medians.

| Dataset | Method | Acc (%) | RR (%) | RRE (°) | RTE (m) |
|---|---|---|---|---|---|
| KITTI (seq. 09–10, 5,584 frames) | CoFiI2P + PnP-RANSAC | **99.53** | **100.00** | **1.04** | **0.26** |
| | I2P-Flow | 89.08 | 98.42 | 1.74 | 0.78 |
| | I2P-Flow + refinement (16 px, chosen on val) | 98.26 | 99.03 | 1.10 | 0.28 |
| nuScenes (13,158 frames) | CoFiI2P + PnP-RANSAC | 90.86 | 98.84 | 1.69 | 0.75 |
| | I2P-Flow (refinement switched off on val) | **92.90** | **99.26** | **1.31** | **0.69** |

Full metric files are in `results/i2pflow/` (ours) and `results/baselines/cofii2p_pnp/` (baseline). The inference
ablation over flow steps K and samples N is in `results/i2pflow/ablation_kn/`.

## What is ours and what is reused

- **Ours:** everything in `i2pflow/`, `scripts/`, `configs/`, `tests/` and `presentation/`. That covers the
  flow head and pose network, the SO(3) / pose-space geometry, data-loader wrappers, the training and evaluation
  pipeline, the uncertainty metrics, the PnP baseline wrapper and the refinement.
- **Reused, not modified:**
  - [CoFiI2P](https://github.com/WHU-USI3DV/CoFiI2P) at commit `ed90edf`: model code, data classes and released
    KITTI/nuScenes checkpoints. The backbone is frozen. We apply a one-line patch to its evaluation script
    (`patches/cofii2p_eval_all_gpu.patch`) so that it respects `CUDA_VISIBLE_DEVICES`.
  - [GeoTransformer](https://github.com/qinzheng93/GeoTransformer) at commit `e7a135a`, only for the compiled
    `geotransformer.ext` CUDA extension that CoFiI2P imports.
  - CoFiI2P's preprocessed KITTI and nuScenes data.

## Repository layout

```
i2pflow/
  geometry/   so3.py (Exp/Log, geodesics, pose errors), camera.py (projection, feature-map sampling)
  flow/       pose_space.py (priors, paths, endpoint <-> velocity for 3dof / 6dof), time_sampling.py
  models/     backbone.py (frozen CoFiI2P features), pose_net.py (re-projection-conditioned DiT),
              flow_head.py (RFM loss, sampler, exact NLL), gaussian_head.py (unimodal head, not used for the results below)
  baselines/  pnp_ransac.py (CoFiI2P + PnP-RANSAC, inlier ratio, Jacobian covariance),
              refine.py (match-gated refinement)
  data/       datasets.py (CoFiI2P loaders, held-out val split, optional per-pass perturbation resampling)
  eval/       metrics.py (Acc/RR/RRE/RTE, KDE NLL, HPD coverage, AUROC), modes.py (mode extraction)
  engine/     trainer.py (single- or multi-GPU via torchrun, EMA, wandb), evaluator.py
configs/      default.yaml + experiment configs; configs/runs/ = exact configs of the two runs in the results table
scripts/      train.py, evaluate.py, dump_matches.py, refine_eval.py, summarize_kn.py, setup_env.sh, slurm/*.sbatch
tests/        CPU unit tests and GPU pipeline tests
results/      baseline and I2P-Flow metric files, K/N ablation, env_freeze.txt (exact package versions)
patches/      the CoFiI2P evaluation patch
```

Not tracked: `third_party/`, `data/`, `checkpoints/`, `runs/` (training outputs) and `logs/`.

## Setup

### 1. Third-party code (pinned)

```bash
git clone https://github.com/WHU-USI3DV/CoFiI2P third_party/CoFiI2P
git -C third_party/CoFiI2P checkout ed90edf51cca540ee76152d91133c7e79b63256c
git -C third_party/CoFiI2P apply ../../patches/cofii2p_eval_all_gpu.patch
git clone https://github.com/qinzheng93/GeoTransformer third_party/GeoTransformer
git -C third_party/GeoTransformer checkout e7a135af4c318ff3b8d7f6c963df094d7e4ea540
```

### 2. Environment

- Python 3.8, `torch==1.13.1+cu116`, `torchvision==0.14.1+cu116`. Use cu116: open3d 0.17's ops are built for it.
- `open3d==0.17.0`, `opencv-python<5`, `numpy<1.25`, `scipy`, `einops`, `fvcore`, `easydict`, `pyquaternion`,
  `nuscenes-devkit`, `pyyaml`, `matplotlib`, `tensorboard<2.15`, `tensorboardX`, `wandb`, `pytest`, `ninja`.
- `results/env_freeze.txt` lists the exact versions used.
- `scripts/setup_env.sh` builds this environment as a uv virtualenv. That is how it was done on the Digital Research
  Alliance of Canada cluster. Edit the paths at the top of the script before using it elsewhere.

Build GeoTransformer's extension with a CUDA 11.x `nvcc`:

```bash
cd third_party/GeoTransformer && CUDA_HOME=<cuda-11.x> pip install --no-build-isolation -e .
```

On SLURM, `sbatch scripts/slurm/build_geotransformer.sbatch` builds the extension and smoke-tests the data loaders.
`scripts/slurm/env.sh` is the environment the SLURM scripts source; adjust its module and venv paths for your cluster.

### 3. Data and checkpoints

- **KITTI Odometry:** CoFiI2P's preprocessed data (~102 GB), from the Google Drive link in the CoFiI2P README.
  `data/kitti` must contain `calib/` and `sequences/NN/{img_P2,img_P3,K_P2,K_P3,pc_npy_with_normal}`.
- **nuScenes:** CoFiI2P's preprocessed data (~124 GB), from the Google Drive link in the CoFiI2P README.
  `data/nuscenes` must contain `train/` and `test/`. A `_val_view/` folder is created there automatically for the
  validation split.
- **Checkpoints:** `cofii2p_kitti.t7` and `cofii2p_nuscenes.t7` from the CoFiI2P README (OneDrive or Baidu Disk),
  placed in `checkpoints/cofii2p/`.

`scripts/slurm/extract_data.sbatch kitti|nuscenes` unpacks the zips. `data/` and `checkpoints/` can be symlinks.

### 4. Tests

```bash
python -m pytest -q tests/          # the GPU tests need a visible GPU and the data
```

## Reproducing the results

All commands run from the repository root. The `sbatch` scripts request L40S GPUs on the Alliance cluster; each one
calls plain `python` or `torchrun` commands, shown below each block for KITTI (for nuScenes, use the nuScenes config,
run directory and `results/baselines/cofii2p_pnp/nuscenes/`). Without SLURM, first activate the environment and add
`data.num_workers=<cores>`, which the scripts otherwise take from the allocated CPUs. Any config key can be overridden
on the command line as `key.sub=value`. Set `wandb.mode=disabled` if you don't use Weights & Biases.

**Baseline (CoFiI2P + PnP-RANSAC)**, about 15–30 min per dataset on one GPU:

```bash
sbatch scripts/slurm/eval_pnp.sbatch configs/kitti_flow.yaml
sbatch scripts/slurm/eval_pnp.sbatch configs/nuscenes_flow.yaml
```

Without SLURM:

```bash
python scripts/evaluate.py --method pnp --config configs/kitti_flow.yaml --split test --tag pnp_test_alliance
```

**Training (6-DoF heads)**, 15,000 steps, about 9.5 h on 4×L40S:

```bash
sbatch scripts/slurm/train_4gpu.sbatch configs/runs/kitti_flow6dof_4gpu_resample.yaml --name kitti_flow6dof_4gpu_resample
sbatch scripts/slurm/train_4gpu.sbatch configs/runs/nusc_flow6dof_4gpu_resample.yaml --name nusc_flow6dof_4gpu_resample
# resume after a time limit:  ... --name <run> --resume runs/<run>/last.pt
```

Without SLURM (4 GPUs on one node):

```bash
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=4 scripts/train.py \
  --config configs/runs/kitti_flow6dof_4gpu_resample.yaml --name kitti_flow6dof_4gpu_resample
```

The files in `configs/runs/` are the exact saved configurations of the runs in the results table. In terms of the shared configs
they are `configs/kitti_flow_6dof.yaml` / `configs/nuscenes_flow_6dof.yaml` plus `data.resample_train=true`,
`train.total_steps=15000`, `train.val_every=1250`, `train.ckpt_every=1250` and `data.num_workers=12`. Each run writes `runs/<run>/{config.yaml,best.pt,last.pt,val_log.jsonl}`;
`best.pt` is chosen by validation Acc.

**Test evaluation** (64 samples, exact likelihoods; about 2–3 h for KITTI and 4 h for nuScenes on one L40S):

```bash
sbatch scripts/slurm/eval_head.sbatch runs/kitti_flow6dof_4gpu_resample/best.pt
sbatch scripts/slurm/eval_head.sbatch runs/nusc_flow6dof_4gpu_resample/best.pt
# writes runs/<run>/eval/best_test.npz and best_test_metrics.json
```

Without SLURM:

```bash
python scripts/evaluate.py --ckpt runs/kitti_flow6dof_4gpu_resample/best.pt --split test --tag best_test \
  --save-samples eval.exact_nll=true
```

**Match-gated refinement:** saves CoFiI2P's matches, evaluates the head on the first 2,056 (KITTI) or 2,000 (nuScenes)
validation frames, chooses the gate on validation and applies it once to the test set (about 1–2 h). It needs
`best_test.npz` from the test evaluation above:

```bash
sbatch scripts/slurm/refine_head.sbatch runs/kitti_flow6dof_4gpu_resample best "" 2056
sbatch --time=6:00:00 scripts/slurm/refine_head.sbatch runs/nusc_flow6dof_4gpu_resample best "" 2000
# writes runs/<run>/eval/best_test_refined{.npz,_metrics.json}
```

Without SLURM (use 2000 instead of 2056 for nuScenes):

```bash
R=runs/kitti_flow6dof_4gpu_resample; M=results/baselines/cofii2p_pnp/kitti
python scripts/dump_matches.py --config $R/config.yaml --split test
python scripts/dump_matches.py --config $R/config.yaml --split val --max-frames 2056
python scripts/evaluate.py --ckpt $R/best.pt --split val --tag best_val data.max_val_frames=2056
python scripts/refine_eval.py --flow-test $R/eval/best_test.npz --matches-test $M/matches_test.npz \
  --flow-val $R/eval/best_val.npz --matches-val $M/matches_val.npz
```

**Ablation of flow steps K and samples N** at test time, on the first 2,000 test frames with `best.pt` and no
retraining (about 2.5 h per dataset on one L40S). It needs `best_test.npz` from the test evaluation above:

```bash
sbatch scripts/slurm/ablate_kn.sbatch runs/kitti_flow6dof_4gpu_resample
sbatch scripts/slurm/ablate_kn.sbatch runs/nusc_flow6dof_4gpu_resample
# writes runs/<run>/eval/abl_K<K>_N<N>_metrics.json and abl_timing.tsv
PYTHONPATH=. python scripts/summarize_kn.py runs/kitti_flow6dof_4gpu_resample runs/nusc_flow6dof_4gpu_resample
```

Without SLURM, run one evaluation per setting (K:N in 10:64, 1:64, 2:64, 5:64, 20:64, 10:4, 10:16, 10:128), e.g.
K=5, N=16:

```bash
python scripts/evaluate.py --ckpt runs/kitti_flow6dof_4gpu_resample/best.pt --split test --tag abl_K5_N16 \
  data.max_test_frames=2000 inference.steps=5 eval.n_samples=16 eval.exact_nll=false
```

The sbatch script also records each run's wall-clock time in `abl_timing.tsv`; without it, the s/frame column of
`summarize_kn.py` is empty.

The N=1 row is not a separate run, because the leave-one-out density estimate needs at least two samples.
`summarize_kn.py` computes it by scoring each of the 64 saved samples in `best_test.npz` on its own.

## Seeds, hardware and compute

- **Seeds:** seed 0 for training. Validation and test perturbations use CoFiI2P's fixed per-frame seeds, so every
  method sees identical test inputs. With `data.resample_train=true`, only the training perturbations are redrawn
  each pass.
- **Hardware:** NVIDIA L40S (48 GB) on the Digital Research Alliance of Canada cluster. Training used 4 GPUs, 64 CPU
  cores and 480 GB RAM; CoFiI2P's data preprocessing is CPU-heavy, so use many loader workers.
- **Compute:** each of the two training runs took about 9.3–9.4 h on 4×L40S (about 38 GPU-hours). In total, about
  2,400 GPU-hours were allocated to the project, including pilot runs, a 3-DoF variant and all evaluations.

## Known limitations

- The Gaussian-head comparison (`configs/kitti_gaussian.yaml`) and the highway hold-out
  (`configs/kitti_flow_highway.yaml`) are implemented but were not run.
- The flow head has a KITTI-specific translation bias (about 0.67 m forward) whose cause we have not found.
- nuScenes validation frames come from data the CoFiI2P backbone was trained on, so its validation numbers are
  optimistic.

## Acknowledgements and AI use

CoFiI2P and GeoTransformer as listed above. This project used Claude (Anthropic) through Claude Code. It assisted with
coding and debugging and with monitoring experiments on the cluster. All design decisions, results and claims were
checked by the author, who is responsible for them.

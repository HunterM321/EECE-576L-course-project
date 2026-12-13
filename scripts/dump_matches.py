"""Save CoFiI2P's 2D-3D matches (the ones its PnP-RANSAC uses) for every frame of a split.

    python scripts/dump_matches.py --config runs/<name>/config.yaml --split test [--max-frames N]

Writes <out>/matches_<split>.npz: index, K, T_gt, offsets, obj (N,3), img (N,2). Matches of frame i are
rows offsets[i]:offsets[i+1]. Used by scripts/refine_eval.py.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from i2pflow.baselines.pnp_ransac import CoFiI2PPnP  # noqa: E402
from i2pflow.config import load_config  # noqa: E402
from i2pflow.data.datasets import build_loader, build_options, gt_pose, to_device  # noqa: E402
from i2pflow.geometry import so3  # noqa: E402
from i2pflow.paths import resolve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    out = resolve(args.out or f"results/baselines/cofii2p_pnp/{cfg.data.dataset}")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    cfg.data.eval_num_workers = cfg.data.num_workers
    loader = build_loader(cfg, args.split, shuffle=False, batch_size=cfg.eval.frames_per_batch)
    pnp = CoFiI2PPnP(build_options(cfg), cfg.backbone.ckpt, device)

    idx, Ks, Tg, objs, imgs, t0 = [], [], [], [], [], time.time()
    for samples in loader:
        samples = [to_device(s, device) for s in samples]
        R_gt, t_gt = gt_pose(samples, device)
        Tg.append(so3.to_matrix(R_gt, t_gt).cpu().numpy())
        for s in samples:
            img_pts, obj_pts = pnp.correspondences(s)
            objs.append(obj_pts.astype(np.float32))
            imgs.append(img_pts.astype(np.float32))
            Ks.append(s["K"].cpu().numpy())
            idx.append(int(s["index"]))
        if len(idx) % 200 < len(samples):
            print(f"  {len(idx)}/{len(loader.dataset)} frames  {time.time() - t0:.0f}s", flush=True)
        if args.max_frames and len(idx) >= args.max_frames:
            break
    offsets = np.concatenate([[0], np.cumsum([len(o) for o in objs])])
    path = out / f"matches_{args.split}.npz"
    np.savez_compressed(path, index=np.array(idx), K=np.stack(Ks), T_gt=np.concatenate(Tg), offsets=offsets,
                        obj=np.concatenate(objs), img=np.concatenate(imgs))
    print(f"saved {len(idx)} frames, {offsets[-1]} matches -> {path}")


if __name__ == "__main__":
    main()

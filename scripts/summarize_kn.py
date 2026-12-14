"""Table of the K/N inference ablation written by scripts/slurm/ablate_kn.sbatch.

    PYTHONPATH=. python scripts/summarize_kn.py runs/kitti_flow6dof_4gpu_resample runs/nusc_flow6dof_4gpu_resample

The N=1 row is not a separate run: the leave-one-out KDE needs N >= 2. It scores each of the 64 saved samples in
eval/best_test.npz on its own over the same frames, i.e. the accuracy of a single draw with K=10.
"""
import json
import os
import sys

import numpy as np

from i2pflow.geometry.so3 import pose_errors

ORDER = [(1, 64), (2, 64), (5, 64), (10, 64), (20, 64), (10, 4), (10, 16), (10, 128)]


def single_draw(ev, max_frames):
    p = os.path.join(ev, "best_test.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p)
    keep = d["index"] < max_frames
    S = d["samples_T"][keep].astype(np.float64)
    G = np.broadcast_to(d["T_gt"][keep][:, None], S.shape)
    rre, _, rte = pose_errors(S, G)
    return dict(n=int(keep.sum()), acc=100 * np.mean((rre < 5) & (rte < 2)), rr=100 * np.mean((rre < 10) & (rte < 5)),
                rre_median=float(np.median(rre)), rte_median=float(np.median(rte)))


def main(runs):
    for run in runs:
        ev = os.path.join(run, "eval")
        timing = {}
        tpath = os.path.join(ev, "abl_timing.tsv")
        if os.path.exists(tpath):
            for line in open(tpath):
                k, n, frames, sec = line.split()
                timing[(int(k), int(n))] = float(sec) / float(frames)
        print(f"\n{run}")
        print(f"{'K':>3} {'N':>4} {'n':>5} {'Acc':>6} {'RR':>6} {'medRRE':>7} {'medRTE':>7} {'best-of-N':>9} {'s/frame':>8}")
        for k, n in ORDER:
            p = os.path.join(ev, f"abl_K{k}_N{n}_metrics.json")
            if not os.path.exists(p):
                print(f"{k:>3} {n:>4}  (missing)")
                continue
            m = json.load(open(p))
            t = timing.get((k, n))
            print(f"{k:>3} {n:>4} {int(m['n']):>5} {m['acc']:6.2f} {m['rr']:6.2f} {m['rre_median']:7.2f} "
                  f"{m['rte_median']:7.2f} {m.get('oracle_acc', float('nan')):9.2f} "
                  f"{t if t is not None else float('nan'):8.3f}")
        m = single_draw(ev, max_frames=2000)
        if m is not None:
            print(f"{10:>3} {1:>4} {m['n']:>5} {m['acc']:6.2f} {m['rr']:6.2f} {m['rre_median']:7.2f} "
                  f"{m['rte_median']:7.2f} {'':>9} {'':>8}")


if __name__ == "__main__":
    main(sys.argv[1:])

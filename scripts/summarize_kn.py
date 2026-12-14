"""Table of the K/N inference ablation written by scripts/slurm/ablate_kn.sbatch.

    python scripts/summarize_kn.py runs/kitti_flow6dof_4gpu_resample runs/nusc_flow6dof_4gpu_resample
"""
import json
import os
import sys

ORDER = [(1, 64), (2, 64), (5, 64), (10, 64), (20, 64), (10, 4), (10, 16), (10, 128)]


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


if __name__ == "__main__":
    main(sys.argv[1:])

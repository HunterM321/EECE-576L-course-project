"""Refine saved flow-head poses with CoFiI2P matches and score them (CPU only).

    python scripts/refine_eval.py --flow-test runs/<name>/eval/best_test.npz \
        --matches-test results/baselines/cofii2p_pnp/kitti/matches_test.npz \
        [--flow-val runs/<name>/eval/best_val.npz --matches-val .../matches_val.npz] [--gates 16,32,64]

With val files, the gate is chosen on val (best Acc) and then applied once to test; without, every gate in
--gates is reported on test. Writes <flow-test dir>/<tag>.npz and <tag>_metrics.json.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from i2pflow.baselines.refine import refine_with_matches  # noqa: E402
from i2pflow.eval import metrics as M  # noqa: E402
from i2pflow.geometry import so3  # noqa: E402

_DATA = {}


def load(flow_path, match_path):
    f, m = np.load(flow_path), np.load(match_path)
    row = {int(i): r for r, i in enumerate(m["index"])}
    keep = np.array([int(i) in row for i in f["index"]])
    if not keep.all():
        print(f"note: {flow_path}: {(~keep).sum()} frames have no matches, dropped")
    fi = np.nonzero(keep)[0]
    mi = np.array([row[int(i)] for i in f["index"][fi]])
    T_gt = f["T_gt"][fi].astype(np.float64)
    gap = np.abs(T_gt - m["T_gt"][mi]).max()
    assert gap < 1e-3, f"flow and match dumps disagree on T_gt (max diff {gap}): different frames/perturbations"
    off, obj, img = m["offsets"], m["obj"], m["img"]  # NpzFile re-reads an array on every access: load once
    return {"T0": f["T_est"][fi].astype(np.float64), "T_gt": T_gt, "index": f["index"][fi], "K": m["K"][mi],
            "obj": [obj[off[j]:off[j + 1]] for j in mi], "img": [img[off[j]:off[j + 1]] for j in mi]}


def _one(args):
    split, i, gate = args
    d = _DATA[split]
    return refine_with_matches(d["T0"][i], d["obj"][i], d["img"][i], d["K"][i], gate_px=gate)


def refine_all(split, gate, pool):
    res = pool.map(_one, [(split, i, gate) for i in range(len(_DATA[split]["T0"]))], chunksize=32)
    T = np.stack([r[0] for r in res])
    acc_flag = np.array([r[1]["accepted"] for r in res])
    n_inl = np.array([r[1]["n_inliers"] for r in res])
    return T, acc_flag, n_inl


def score(T, T_gt):
    rre, rre_geo, rte = so3.pose_errors(T, T_gt)
    s = M.accuracy_metrics(rre, rte)
    return {k: float(v) for k, v in s.items()}, rre, rte


def line(name, s, extra=""):
    return (f"{name:>14}  Acc {s['acc']:6.2f}  RR {s['rr']:6.2f}  med RRE {s['rre_median']:5.2f}  "
            f"med RTE {s['rte_median']:5.2f}  mean RRE {s['rre_mean']:5.2f}  mean RTE {s['rte_mean']:5.2f}{extra}")


def sweep(split, gates, pool):
    d = _DATA[split]
    s0, rre0, rte0 = score(d["T0"], d["T_gt"])
    print(f"[{split}] n={len(d['T0'])}")
    print(line("flow", s0))
    out = {}
    for g in gates:
        T, accepted, _ = refine_all(split, g, pool)
        s, rre, rte = score(T, d["T_gt"])
        ok0, ok = (rre0 < 5) & (rte0 < 2), (rre < 5) & (rte < 2)
        print(line(f"gate {g:g}px", s, f"  accepted {accepted.mean() * 100:5.1f}%  fixed {(ok & ~ok0).sum()}"
                                       f"  broke {(ok0 & ~ok).sum()}"))
        out[g] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow-test", required=True)
    ap.add_argument("--matches-test", required=True)
    ap.add_argument("--flow-val", default=None)
    ap.add_argument("--matches-val", default=None)
    ap.add_argument("--gates", default="0,8,16,32,64,128", help="pixels; 0 = no refinement (flow pose kept)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    args = ap.parse_args()
    gates = [float(g) for g in args.gates.split(",")]

    _DATA["test"] = load(args.flow_test, args.matches_test)
    if args.flow_val:
        _DATA["val"] = load(args.flow_val, args.matches_val)
    with Pool(args.workers) as pool:
        if args.flow_val:
            val = sweep("val", gates, pool)
            gate = max(gates, key=lambda g: (val[g]["acc"], -val[g]["rre_median"]))
            print(f"chosen on val: gate {gate:g}px")
        else:
            sweep("test", gates, pool)
            return
        d = _DATA["test"]
        s0, _, _ = score(d["T0"], d["T_gt"])
        T, accepted, n_inl = refine_all("test", gate, pool)
    s, _, _ = score(T, d["T_gt"])
    print(f"[test] n={len(T)}")
    print(line("flow", s0))
    print(line(f"refined {gate:g}px", s, f"  accepted {accepted.mean() * 100:.1f}%"))

    out_dir = Path(args.flow_test).parent
    tag = args.tag or Path(args.flow_test).stem + "_refined"
    np.savez_compressed(out_dir / f"{tag}.npz", T_est=T.astype(np.float32), T_gt=d["T_gt"].astype(np.float32),
                        index=d["index"], accepted=accepted, n_inliers=n_inl)
    with open(out_dir / f"{tag}_metrics.json", "w") as fh:
        json.dump({**s, "gate_px": gate, "accepted_frac": float(accepted.mean()), "flow": s0,
                   "val": {f"{g:g}": v for g, v in val.items()}}, fh, indent=2)
    print(f"saved -> {out_dir}/{tag}.npz, {tag}_metrics.json")


if __name__ == "__main__":
    main()

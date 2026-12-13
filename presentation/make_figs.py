"""Figures for the presentation, from the saved test evaluations (no GPU needed).

    python presentation/make_figs.py      # writes presentation/figs/*.pdf
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from i2pflow.eval.metrics import coverage_curve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "presentation", "figs")
FLOW = {"kitti": "runs/kitti_flow3dof_v1b/eval/last_test.npz", "nusc": "runs/nusc_flow3dof_v1/eval/last_test.npz"}
PNP = {"kitti": "results/baselines/cofii2p_pnp/kitti/pnp_test_alliance.npz",
       "nusc": "results/baselines/cofii2p_pnp/nuscenes/pnp_test_alliance.npz"}
BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42,
})


def load(path):
    return np.load(os.path.join(ROOT, path))


def calibration():
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6), sharey=True)
    for ax, (ds, name) in zip(axes, [("kitti", "KITTI"), ("nusc", "nuScenes")]):
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":", label="ideal")
        for path, lab, col, ls, mk in [(FLOW[ds], "I2P-Flow (ours)", BLUE, "-", "o"),
                                       (PNP[ds], "PnP-RANSAC + cov.", ORANGE, "--", "s")]:
            a, cov, mae = coverage_curve(load(path)["hpd_level"])
            ax.plot(a, cov, color=col, lw=2, ls=ls, marker=mk, ms=3.5, label=f"{lab}")
        ax.set_title(name, fontsize=10, color=INK)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xlabel(r"nominal HPD level $\alpha$")
    axes[0].set_ylabel("frames with GT inside")
    axes[1].legend(loc="upper left", fontsize=7.5, handlelength=2.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "calibration.pdf"), bbox_inches="tight")
    plt.close(fig)


def in_gt_frame(T, T_gt):
    """Camera centre (x right, z forward) and heading of poses T, in the GT camera's ground plane."""
    R, t = T[..., :3, :3], T[..., :3, 3]
    c = -np.einsum("...ji,...j->...i", R, t)                     # camera centre in the cloud frame
    Rg, tg = T_gt[:3, :3], T_gt[:3, 3]
    c_rel = c @ Rg.T + tg                                         # = position in the GT camera frame
    fwd = np.einsum("ij,...kj->...ki", Rg, R)[..., 2]             # Rg R^T e_z: forward axis
    return c_rel[..., [0, 2]], fwd[..., [0, 2]]


def examples(frames, lim=6.0):
    f, p = load(FLOW["nusc"]), load(PNP["nusc"])
    fig, axes = plt.subplots(1, len(frames), figsize=(2.55 * len(frames), 2.75))
    for ax, i in zip(np.atleast_1d(axes), frames):
        Tg = f["T_gt"][i].astype(np.float64)
        S = f["samples_T"][i].astype(np.float64)
        xy, d = in_gt_frame(S, Tg)
        ax.quiver(xy[:, 0], xy[:, 1], d[:, 0], d[:, 1], color=BLUE, alpha=0.55, scale=14, width=0.012,
                  headwidth=3, label="flow samples")
        pxy, pd = in_gt_frame(p["T_est"][i].astype(np.float64)[None], Tg)
        head = dict(scale=14, width=0.012, headwidth=3, zorder=8)    # same style as the flow samples
        ax.quiver([0], [0], [0], [1], color=INK, label="ground truth", **head)  # GT: +z in its own frame
        px, pz = pxy[0]
        if max(abs(px), abs(pz)) > lim:  # off the plot: draw it on the border, in its direction
            px, pz = np.array([px, pz]) / max(abs(px), abs(pz)) * (lim * 0.88)
        hd = pd[0] / max(np.linalg.norm(pd[0]), 1e-9)
        ax.quiver([px], [pz], [hd[0]], [hd[1]], color=ORANGE, label="PnP-RANSAC", **head)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xlabel("x (m)", fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("z, forward (m)", fontsize=8)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(OUT, "examples_nusc.pdf"), bbox_inches="tight")
    plt.close(fig)


def scene(seq=9, i=500, phi=55.0, el=16.0, depth=6.0):
    """Slide 2: a KITTI camera image above an oblique 3D view of the same frame's LiDAR scan, with the
    camera's view frustum (image on its far plane) drawn where the camera actually is."""
    import sys
    from matplotlib.transforms import Affine2D
    sys.path.insert(0, os.path.join(ROOT, "third_party", "CoFiI2P"))
    from data.kitti import KittiCalibHelper
    d = os.path.join(ROOT, "data", "kitti", "sequences", f"{seq:02d}")
    img = load(os.path.join(d, "img_P2", f"{i:06d}.npy"))[..., ::-1]  # stored BGR
    raw = load(os.path.join(d, "pc_npy_with_normal", f"{i:06d}.npy"))
    pc, sn = raw[:3], raw[4:7]
    cal = KittiCalibHelper(os.path.join(ROOT, "data", "kitti"))
    P = cal.get_matrix(seq, "P2") @ cal.get_matrix(seq, "Tr")
    x, y, z = P[:3, :3] @ pc + P[:3, 3:]                           # camera frame: x right, y down, z fwd
    up = np.abs((P[:3, :3] @ sn)[1])                               # |normal . vertical|: ~1 on the road
    K = load(os.path.join(d, "K_P2", f"{i:06d}.npy"))
    H, W = img.shape[:2]

    cp, sp, ce, se = np.cos(np.radians(phi)), np.sin(np.radians(phi)), np.cos(np.radians(el)), np.sin(np.radians(el))

    def depth_of(x, z):
        return z * cp - x * sp

    def proj(x, y, z):
        """Orthographic view from behind-right and slightly above, looking `phi` deg left of the camera's
        forward axis (0 = over the shoulder, 90 = pure side view), tilted down by `el`."""
        f, l, u = z, -x, 1.65 - y                                  # forward, left, up (road at u = 0)
        return f * sp - l * cp, u * ce + (f * cp + l * sp) * se

    h = 1.65 - y
    keep = (z > -6) & (z < 34) & (np.abs(x) < 12) & (h < 7)
    pu, pv = proj(x[keep], y[keep], z[keep])
    ulim, vlim = np.percentile(pu, [0.2, 99.8]), np.percentile(pv, [0.2, 99.8])

    wid = 3.4                                                      # panel heights follow their aspect ratios
    h0, h1 = wid * H / W, wid * np.ptp(vlim) / np.ptp(ulim)
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(wid, h0 + h1 + 0.35), gridspec_kw={"height_ratios": [h0, h1]})
    a0.imshow(img); a0.axis("off")
    a0.set_title("camera image $I$ and LiDAR scan $P$", fontsize=9, color=INK, pad=3)

    gnd = keep & ((h < 0.25) | ((up > 0.85) & (h < 1.0)))
    obj = keep & ~gnd
    a1.scatter(*proj(x[gnd], y[gnd], z[gnd]), s=0.03, color="#d6d5d0", lw=0, rasterized=True)
    order = np.argsort(-depth_of(x[obj], z[obj]))                  # far points first
    xo, yo, zo, ho = x[obj][order], y[obj][order], z[obj][order], h[obj][order]
    a1.scatter(*proj(xo, yo, zo), s=0.25, c=np.clip(ho, 0, 5), cmap="Greys", vmin=-2.0, vmax=5.0,
               lw=0, rasterized=True)

    # frustum: apex at the camera, far plane at `depth` m carrying the image
    corners = {(u, v): ((u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth)
               for u in (0, W) for v in (0, H)}
    o = proj(0.0, 0.0, 0.0)
    c00, cW0, c0H = [np.array(proj(*corners[k])) for k in [(0, 0), (W, 0), (0, H)]]
    ex, ey = (cW0 - c00) / W, (c0H - c00) / H                     # pixel (u, v) -> c00 + u ex + v ey (exact:
    A = Affine2D(np.array([[ex[0], ey[0], c00[0]],                 # a plane under an orthographic view)
                           [ex[1], ey[1], c00[1]], [0, 0, 1]]))
    a1.imshow(img, extent=(0, W, H, 0), transform=A + a1.transData, alpha=0.9, zorder=4,
              interpolation="bilinear")
    ring = [(0, 0), (W, 0), (W, H), (0, H), (0, 0)]
    pu, pv = zip(*[proj(*corners[k]) for k in ring])
    a1.plot(pu, pv, color=BLUE, lw=1.2, zorder=5)
    for k in ring[:4]:
        cu, cv = proj(*corners[k])
        a1.plot([o[0], cu], [o[1], cv], color=BLUE, lw=1.2, zorder=5)
    a1.scatter(*o, s=18, color=BLUE, zorder=6)
    a1.text(o[0] - 0.6, o[1] - 0.6, "$T$", color=BLUE, fontsize=11, ha="right", va="top", zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    a1.set_xlim(*ulim); a1.set_ylim(*vlim)                          # (imshow above reset them)
    a1.set_aspect("equal"); a1.axis("off")
    fig.tight_layout(h_pad=0.1)
    fig.savefig(os.path.join(OUT, "scene_kitti.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    scene()
    calibration()
    examples([9144, 2998, 9856])
    print("wrote", OUT)

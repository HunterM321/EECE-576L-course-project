"""Refine a flow-head pose with CoFiI2P's 2D-3D matches.

The flow pose is used as a gate: only matches that re-project within `gate_px` of their image point under
the flow pose are kept, then RANSAC-PnP (the same 8 px threshold as the CoFiI2P baseline) and an LM polish
run on that subset. The refined pose is accepted only if it stays within `max_jump` of the flow pose;
otherwise the flow pose is kept. This keeps the flow head's global estimate (it never jumps to a far-away
PnP solution) while letting the matches fix small rotation / translation errors.
"""
import cv2
import numpy as np


def rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def refine_with_matches(T0, obj, img, K, gate_px=32.0, reproj_px=8.0, iters=1000, min_inliers=8,
                        max_jump=(10.0, 3.0)):
    """T0: 4x4 initial pose (points -> camera); obj: (N,3) points; img: (N,2) pixels; K: 3x3.

    Returns (T, info) where info has n_gated, n_inliers, accepted."""
    info = {"n_gated": 0, "n_inliers": 0, "accepted": False}
    if gate_px <= 0 or len(obj) < min_inliers:
        return T0, info
    obj = np.ascontiguousarray(obj, dtype=np.float64)
    img = np.ascontiguousarray(img, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    rvec0, _ = cv2.Rodrigues(T0[:3, :3])
    tvec0 = T0[:3, 3:].astype(np.float64).copy()
    z = obj @ T0[:3, :3].T[:, 2] + T0[2, 3]
    proj, _ = cv2.projectPoints(obj, rvec0, tvec0, K, None)
    err = np.linalg.norm(proj[:, 0] - img, axis=1)
    g = (err < gate_px) & (z > 0)
    info["n_gated"] = int(g.sum())
    if g.sum() < min_inliers:
        return T0, info
    og, ig = obj[g], img[g]
    ok, rvec, tvec, inl = cv2.solvePnPRansac(og, ig, K, None, rvec=rvec0.copy(), tvec=tvec0.copy(),
                                             useExtrinsicGuess=True, iterationsCount=iters,
                                             reprojectionError=reproj_px)
    if not ok or inl is None or len(inl) < min_inliers:
        return T0, info
    inl = inl[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(og[inl], ig[inl], K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, tvec[:, 0]
    info["n_inliers"] = int(len(inl))
    # stay near the flow estimate: compare rotations and camera centres
    d_rot = rot_angle_deg(R @ T0[:3, :3].T)
    d_ctr = np.linalg.norm(-R.T @ T[:3, 3] + T0[:3, :3].T @ T0[:3, 3])
    if d_rot > max_jump[0] or d_ctr > max_jump[1] or not np.all(np.isfinite(T)):
        return T0, info
    info["accepted"] = True
    return T, info

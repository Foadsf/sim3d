"""Automated ground-truth evaluation oracle for trajectory and 3D mesh accuracy."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from sim3d.math_se3 import quat_wxyz_to_rotmat, so3_log

def load_tum_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load TUM trajectory returning (timestamps_s, positions_N3, rotations_N33)."""
    ts, pos, rots = [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = [float(x) for x in line.split()]
        ts.append(p[0])
        pos.append(p[1:4])
        qx, qy, qz, qw = p[4:8]
        rots.append(quat_wxyz_to_rotmat(np.array([qw, qx, qy, qz], dtype=np.float64)))
    return np.asarray(ts, dtype=np.float64), np.asarray(pos, dtype=np.float64), np.asarray(rots, dtype=np.float64)

def load_ply_vertices(path: Path) -> np.ndarray:
    """Load vertices from an ASCII PLY file (mesh or point cloud)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    n_verts = 0
    header_end = 0
    for i, line in enumerate(lines):
        if line.startswith("element vertex"):
            n_verts = int(line.split()[2])
        elif line.strip() == "end_header":
            header_end = i + 1
            break
    verts = np.zeros((n_verts, 3), dtype=np.float64)
    for i in range(n_verts):
        parts = lines[header_end + i].split()
        verts[i] = [float(parts[0]), float(parts[1]), float(parts[2])]
    return verts

def umeyama_align(
    est_pts: np.ndarray,
    gt_pts: np.ndarray,
    with_scale: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute optimal Sim(3) or SE(3) alignment minimizing ||gt - (s*R*est + t)||^2."""
    P = np.asarray(est_pts, dtype=np.float64).T  # (3, N)
    Q = np.asarray(gt_pts, dtype=np.float64).T   # (3, N)
    n = P.shape[1]
    if n < 3:
        raise ValueError("Umeyama alignment requires at least 3 corresponding points.")
    mu_p = np.mean(P, axis=1, keepdims=True)
    mu_q = np.mean(Q, axis=1, keepdims=True)
    Pc = P - mu_p
    Qc = Q - mu_q

    sigma = (Qc @ Pc.T) / float(n)
    U, D, Vt = np.linalg.svd(sigma)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        S[2, 2] = -1.0
    R = U @ S @ Vt

    if with_scale:
        var_p = float(np.sum(Pc * Pc) / float(n))
        scale = float(np.trace(np.diag(D) @ S) / max(var_p, 1e-12))
    else:
        scale = 1.0
    t = (mu_q - scale * (R @ mu_p)).ravel()
    return scale, R, t

def evaluate_trajectory(
    est_tum: Path,
    gt_tum: Path,
    max_dt_s: float = 0.02,
) -> dict[str, float]:
    """Compute SE(3) ATE, Sim(3) ATE, metric scale error (%), RPE, and gravity alignment error."""
    t_est, p_est, R_est = load_tum_trajectory(est_tum)
    t_gt, p_gt, R_gt = load_tum_trajectory(gt_tum)

    # Nearest-timestamp association
    idx_gt = np.searchsorted(t_gt, t_est)
    idx_gt = np.clip(idx_gt, 0, len(t_gt) - 1)
    idx_prev = np.clip(idx_gt - 1, 0, len(t_gt) - 1)
    choose_prev = np.abs(t_gt[idx_prev] - t_est) < np.abs(t_gt[idx_gt] - t_est)
    matched = np.where(choose_prev, idx_prev, idx_gt)
    valid = np.abs(t_gt[matched] - t_est) <= max_dt_s

    P = p_est[valid]
    Q = p_gt[matched[valid]]
    Re = R_est[valid]
    Rg = R_gt[matched[valid]]

    _, R_se3, t_se3 = umeyama_align(P, Q, with_scale=False)
    P_se3 = (P @ R_se3.T) + t_se3[None, :]
    err_se3 = np.linalg.norm(Q - P_se3, axis=1)

    scale_sim3, R_sim3, t_sim3 = umeyama_align(P, Q, with_scale=True)
    P_sim3 = scale_sim3 * (P @ R_sim3.T) + t_sim3[None, :]
    err_sim3 = np.linalg.norm(Q - P_sim3, axis=1)

    # Relative translation error between consecutive frames
    dP = np.diff(P_se3, axis=0)
    dQ = np.diff(Q, axis=0)
    rpe_trans = np.linalg.norm(dQ - dP, axis=1)

    # Rotation & gravity-vector error after SE(3) alignment
    rot_errs_deg = []
    grav_errs_deg = []
    g_hat = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    for r_e, r_g in zip(Re, Rg):
        r_aligned = R_se3 @ r_e
        rot_errs_deg.append(float(np.degrees(np.linalg.norm(so3_log(r_g.T @ r_aligned)))))
        g_est_b = r_e.T @ g_hat
        g_gt_b = r_g.T @ g_hat
        cos_a = float(np.clip(np.dot(g_est_b, g_gt_b), -1.0, 1.0))
        grav_errs_deg.append(float(np.degrees(np.arccos(cos_a))))

    return {
        "n_matched": int(np.sum(valid)),
        "ate_se3_rmse_mm": float(np.sqrt(np.mean(err_se3 ** 2)) * 1000.0),
        "ate_sim3_rmse_mm": float(np.sqrt(np.mean(err_sim3 ** 2)) * 1000.0),
        "scale_factor": float(scale_sim3),
        "scale_error_pct": float(abs(scale_sim3 - 1.0) * 100.0),
        "rpe_trans_rmse_mm": float(np.sqrt(np.mean(rpe_trans ** 2)) * 1000.0) if len(rpe_trans) else 0.0,
        "rot_rmse_deg": float(np.sqrt(np.mean(np.square(rot_errs_deg)))),
        "gravity_rmse_deg": float(np.sqrt(np.mean(np.square(grav_errs_deg)))),
    }

def evaluate_reconstruction(
    est_points: np.ndarray,
    gt_points: np.ndarray,
    thresholds_mm: tuple[float, ...] = (0.5, 1.0, 2.0),
) -> dict[str, float]:
    """Compute asymmetric accuracy, completeness, Chamfer distance, and F-scores."""
    est = np.asarray(est_points, dtype=np.float64)
    gt = np.asarray(gt_points, dtype=np.float64)
    tree_gt = cKDTree(gt)
    tree_est = cKDTree(est)

    d_acc, _ = tree_gt.query(est, k=1)  # est -> gt (accuracy)
    d_cmp, _ = tree_est.query(gt, k=1)  # gt -> est (completeness)

    res: dict[str, float] = {
        "accuracy_mean_mm": float(np.mean(d_acc) * 1000.0),
        "completeness_mean_mm": float(np.mean(d_cmp) * 1000.0),
        "chamfer_l1_mm": float(0.5 * (np.mean(d_acc) + np.mean(d_cmp)) * 1000.0),
    }
    for thr_mm in thresholds_mm:
        thr_m = thr_mm * 1e-3
        prec = float(np.mean(d_acc <= thr_m))
        rec = float(np.mean(d_cmp <= thr_m))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        tag = str(thr_mm).replace(".", "p")
        res[f"fscore_{tag}mm"] = f1
    return res

def evaluate_zoom_intrinsics(
    est_intrinsics_csv: Path,
    gt_intrinsics_csv: Path,
) -> dict[str, float]:
    """Score per-frame focal length & principal point self-calibration under zoom / focus breathing."""
    import csv

    def _load(p: Path) -> dict[int, dict[str, float]]:
        out = {}
        with p.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                out[int(row["image_id"])] = {
                    "fx": float(row["fx"]),
                    "fy": float(row["fy"]),
                    "cx": float(row["cx"]),
                    "cy": float(row["cy"]),
                }
        return out

    est = _load(est_intrinsics_csv)
    gt = _load(gt_intrinsics_csv)
    common = sorted(set(est).intersection(gt))
    if not common:
        return {"n_matched": 0, "fx_rel_rmse_pct": 100.0, "fx_rel_max_pct": 100.0, "pp_rmse_px": 999.0}

    fx_rel = [abs(est[i]["fx"] - gt[i]["fx"]) / max(gt[i]["fx"], 1e-6) * 100.0 for i in common]
    pp_err = [np.hypot(est[i]["cx"] - gt[i]["cx"], est[i]["cy"] - gt[i]["cy"]) for i in common]
    return {
        "n_matched": len(common),
        "fx_rel_rmse_pct": float(np.sqrt(np.mean(np.square(fx_rel)))),
        "fx_rel_max_pct": float(np.max(fx_rel)),
        "pp_rmse_px": float(np.sqrt(np.mean(np.square(pp_err)))),
    }

def evaluate_loop_closures(
    est_loops_json: Path,
    gt_loops_json: Path,
    frame_tol: int = 3,
) -> dict[str, float]:
    """Compute Precision, Recall, and F1 of a SLAM place-recognition / loop-closure module."""
    import json

    est = json.loads(est_loops_json.read_text(encoding="utf-8"))
    gt = json.loads(gt_loops_json.read_text(encoding="utf-8"))

    matched_gt = set()
    tp = 0
    for e in est:
        eq, em = int(e["query_frame_idx"]), int(e["match_frame_idx"])
        hit = False
        for g_idx, g in enumerate(gt):
            if abs(eq - int(g["query_frame_idx"])) <= frame_tol and abs(em - int(g["match_frame_idx"])) <= frame_tol:
                hit = True
                matched_gt.add(g_idx)
                break
        if hit:
            tp += 1

    prec = tp / len(est) if est else 0.0
    rec = len(matched_gt) / len(gt) if gt else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {
        "n_gt_loops": len(gt),
        "n_est_loops": len(est),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
    }


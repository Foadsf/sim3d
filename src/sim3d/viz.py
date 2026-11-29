"""Self-contained HTML viewer for one simulated dataset and, optionally, a blind scan of it.

``sim3d viz DATASET [--scan SCAN_DIR] [-o view.html]`` writes a single HTML file (three.js from a CDN,
all data inline) showing the scene mesh, the ground-truth phone trajectory and camera frusta, the
rendered camera frames, the IMU stream, and — with ``--scan`` — the scanner's trajectory and point
cloud aligned to the world by the same rigid SE(3) Umeyama fit the end-to-end test uses, coloured by
distance to the true surface, plus the trajectory and geometry metrics.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np

from sim3d.eval_oracle import (
    evaluate_reconstruction,
    evaluate_trajectory,
    load_ply_vertices,
    load_tum_trajectory,
    umeyama_align,
)

MAX_CLOUD_POINTS = 60000


def _b64_f32(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode("ascii")


def _b64_u8(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode("ascii")


def _load_ply_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    nv = nf = 0
    i = 0
    for i, line in enumerate(lines):
        if line.startswith("element vertex"):
            nv = int(line.split()[-1])
        elif line.startswith("element face"):
            nf = int(line.split()[-1])
        elif line.strip() == "end_header":
            break
    body = lines[i + 1:]
    verts = np.array([[float(x) for x in body[k].split()[:3]] for k in range(nv)])
    faces = np.array([[int(x) for x in body[nv + k].split()[1:4]] for k in range(nf)], dtype=np.int32)
    return verts, faces


def _load_ply_colors(path: Path) -> np.ndarray | None:
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        end = lines.index("end_header")
    except ValueError:
        return None
    if not any(line.strip() == "property uchar red" for line in lines[:end]):
        return None
    rows = [line.split() for line in lines[end + 1:] if line.strip()]
    return np.array([[int(r[3]), int(r[4]), int(r[5])] for r in rows if len(r) >= 6], dtype=np.uint8)


def _quat_wxyz_to_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _colmap_frames(ds: Path) -> list[dict]:
    """Camera centres and world-from-camera rotations per image from colmap_gt/images.txt."""
    cams: dict[int, dict] = {}
    for line in (ds / "colmap_gt" / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        cams[int(p[0])] = {"model": p[1], "w": int(p[2]), "h": int(p[3]), "params": [float(x) for x in p[4:8]]}
    frames = []
    lines = [ln for ln in (ds / "colmap_gt" / "images.txt").read_text(encoding="utf-8").splitlines()
             if not ln.startswith("#")]
    for k in range(0, len(lines) - 1, 2):
        p = lines[k].split()
        if len(p) < 10:
            continue
        q = np.array([float(x) for x in p[1:5]])
        t = np.array([float(x) for x in p[5:8]])
        R_cw = _quat_wxyz_to_R(q)
        R_wc = R_cw.T
        frames.append({
            "name": p[9],
            "camera": cams[int(p[8])],
            "C": (-R_wc @ t).tolist(),
            "R_wc": R_wc.tolist(),
        })
    return frames


def _image_streams(ds: Path) -> dict[str, list[dict]]:
    streams: dict[str, list[dict]] = {}
    for cam_dir in sorted(p for p in ds.iterdir() if p.is_dir() and (p / "data.csv").exists()):
        if cam_dir.name.startswith("imu"):
            continue
        items = []
        with (cam_dir / "data.csv").open(encoding="utf-8") as fh:
            for row in csv.reader(fh):
                if not row or row[0].startswith("#"):
                    continue
                png = cam_dir / "data" / row[1]
                if not png.exists():
                    continue
                t = float(row[2]) if len(row) > 2 else int(row[0]) * 1e-9
                item = {"t": t, "png": base64.b64encode(png.read_bytes()).decode("ascii")}
                depth = cam_dir / "depth" / row[1]
                if depth.exists():
                    item["depth"] = base64.b64encode(depth.read_bytes()).decode("ascii")
                items.append(item)
        streams[cam_dir.name] = items
    return streams


def _imu(ds: Path) -> dict[str, list[float]] | None:
    f = ds / "imu0" / "data.csv"
    if not f.exists():
        return None
    a = np.loadtxt(f, delimiter=",", comments="#")
    return {"t": (a[:, 0] * 1e-9).round(5).tolist(), "gyro": a[:, 1:4].round(4).tolist(),
            "acc": a[:, 4:7].round(4).tolist()}


def _scene_colors(ds: Path, n_faces: int) -> np.ndarray:
    try:
        from sim3d.config import SceneConfig
        from sim3d.scene import build_scene

        man = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
        sc = dict(man["config"]["scene"])
        for key, val in list(sc.items()):
            if isinstance(val, list):
                sc[key] = tuple(val)
        mesh, _, _ = build_scene(SceneConfig(**sc), int(man["config"]["master_seed"]))
        if len(mesh.faces) == n_faces:
            return np.asarray(mesh.face_albedo)
    except Exception:  # noqa: BLE001 - colours are cosmetic; fall back to grey
        pass
    return np.full((n_faces, 3), 0.7)


def build_view_data(ds: Path, scan: Path | None) -> dict:
    ds = Path(ds)
    verts, faces = _load_ply_mesh(ds / "gt_mesh.ply")
    face_rgb = _scene_colors(ds, len(faces))
    # Unshared triangles so each face keeps its own flat colour.
    tri = verts[faces].reshape(-1, 3)
    tri_rgb = np.repeat(face_rgb, 3, axis=0)

    t_gt, p_gt, R_gt = load_tum_trajectory(ds / "gt_trajectory.tum")
    frames = _colmap_frames(ds)
    streams = _image_streams(ds)
    # Body->camera extrinsic per stream (from its first frame and the nearest GT body pose), so the
    # viewer can move a live frustum along the continuous GT trajectory between frames.
    body_to_cam = {}
    for name, items in streams.items():
        fr = next((f for f in frames if f["name"].startswith(name + "/")), None)
        if fr is None or not items:
            continue
        k = int(np.argmin(np.abs(t_gt - items[0]["t"])))
        R_wb, p_wb = R_gt[k], p_gt[k]
        R_wc, C = np.array(fr["R_wc"]), np.array(fr["C"])
        body_to_cam[name] = {"R_bc": (R_wb.T @ R_wc).round(6).tolist(), "p_bc": (R_wb.T @ (C - p_wb)).round(6).tolist(),
                             "camera": fr["camera"]}
    data: dict = {
        "dataset": ds.name,
        "mesh": {"pos": _b64_f32(tri), "rgb": _b64_f32(tri_rgb)},
        "gt": {"t": t_gt.round(5).tolist(), "p": p_gt.round(6).tolist(), "R": R_gt.round(6).tolist()},
        "frames": frames,
        "streams": streams,
        "body_to_cam": body_to_cam,
        "imu": _imu(ds),
    }
    lm = ds / "gt_landmarks.ply"
    if lm.exists():
        data["landmarks"] = _b64_f32(load_ply_vertices(lm))
    try:
        man = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
        data["config"] = {"seed": man["config"].get("master_seed"), "name": man["config"].get("name"),
                          "backend": man["config"].get("backend")}
    except (OSError, KeyError, ValueError):
        pass

    if scan is not None:
        scan = Path(scan)
        est_traj, est_ply = scan / "est_trajectory.tum", scan / "est_reconstruction.ply"
        metrics: dict = {"trajectory": evaluate_trajectory(est_traj, ds / "gt_trajectory.tum")}
        t_est, p_est, _ = load_tum_trajectory(est_traj)
        idx = np.clip(np.searchsorted(t_gt, t_est), 0, len(t_gt) - 1)
        _, R, t = umeyama_align(p_est, p_gt[idx], with_scale=False)
        data["est"] = {"t": t_est.round(5).tolist(), "p": (p_est @ R.T + t).round(6).tolist(),
                       "gt_p": p_gt[idx].round(6).tolist()}
        if est_ply.exists():
            pts = load_ply_vertices(est_ply) @ R.T + t
            rgb = _load_ply_colors(est_ply)
            from sim3d.scene import TriangleMesh

            gt_mesh = TriangleMesh(verts, faces, face_rgb, np.full(len(faces), 0.5))
            gt_dense, _ = gt_mesh.sample_surface_points(8000, np.random.default_rng(0))
            metrics["geometry"] = evaluate_reconstruction(pts, gt_dense, thresholds_mm=(2.0, 5.0, 10.0))
            from scipy.spatial import cKDTree

            fine, _ = gt_mesh.sample_surface_points(200000, np.random.default_rng(1))
            err_mm = cKDTree(fine).query(pts)[0] * 1000.0
            keep = np.arange(len(pts))
            if len(pts) > MAX_CLOUD_POINTS:
                keep = np.random.default_rng(2).choice(len(pts), MAX_CLOUD_POINTS, replace=False)
            data["cloud"] = {"pos": _b64_f32(pts[keep]), "err": _b64_f32(err_mm[keep]), "n_total": int(len(pts))}
            if rgb is not None and len(rgb) == len(pts):
                data["cloud"]["rgb"] = _b64_u8(rgb[keep])
        data["metrics"] = metrics
        data["gates"] = {"points": 400, "ate_mm": 15.0, "scale_pct": 5.0, "acc_mm": 12.0, "f10": 0.65}
    return data


def write_view(ds: Path, scan: Path | None, out: Path, title: str | None = None) -> Path:
    data = build_view_data(ds, scan)
    template = (Path(__file__).with_name("viz_template.html")).read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = template.replace("__TITLE__", title or "sim3d viewer").replace("__DATA__", payload)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def cmd_viz(args: argparse.Namespace) -> int:
    out = write_view(args.dataset, args.scan, args.out, args.title)
    print(json.dumps({"html": str(out.resolve()), "bytes": out.stat().st_size}))
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("viz", help="Write a self-contained 3D HTML viewer for a dataset (and scan)")
    p.add_argument("dataset", type=Path, help="dataset directory written by `sim3d run`")
    p.add_argument("--scan", type=Path, help="scanner output directory (est_trajectory.tum, est_reconstruction.ply)")
    p.add_argument("-o", "--out", type=Path, default=Path("sim3d_view.html"))
    p.add_argument("--title", default=None)
    p.set_defaults(func=cmd_viz)

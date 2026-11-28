"""Deterministic triangle-mesh scenes, OBJ loader, surface sampling, and ASCII PLY I/O."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from sim3d.config import SceneConfig
from sim3d.math_se3 import make_rng

@dataclass(frozen=True)
class TriangleMesh:
    vertices: np.ndarray        # (V, 3) float64
    faces: np.ndarray           # (F, 3) int32
    face_albedo: np.ndarray     # (F, 3) float64 in [0, 1]
    face_roughness: np.ndarray  # (F,) float64 in [0.05, 1.0]

    def face_normals(self) -> np.ndarray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.maximum(norms, 1e-12)

    def sample_surface_points(self, n_points: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Area-weighted uniform surface sampling returning (points_xyz, colors_rgb_0_1)."""
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        probs = areas / np.sum(areas)
        f_idx = rng.choice(len(self.faces), size=n_points, replace=True, p=probs)
        r1 = np.sqrt(rng.random(n_points))
        r2 = rng.random(n_points)
        pts = (
            (1.0 - r1)[:, None] * v0[f_idx]
            + (r1 * (1.0 - r2))[:, None] * v1[f_idx]
            + (r1 * r2)[:, None] * v2[f_idx]
        )
        cols = self.face_albedo[f_idx]
        return pts, cols

def _make_box(
    center: tuple[float, float, float],
    extents: tuple[float, float, float],
    albedo: tuple[float, float, float],
    roughness: float,
) -> TriangleMesh:
    cx, cy, cz = center
    hx, hy, hz = extents[0] * 0.5, extents[1] * 0.5, extents[2] * 0.5
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 1, 5], [0, 5, 4],  # -Y
            [2, 3, 7], [2, 7, 6],  # +Y
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
        ],
        dtype=np.int32,
    )
    alb = np.tile(np.asarray(albedo, dtype=np.float64), (len(faces), 1))
    rgh = np.full(len(faces), float(roughness), dtype=np.float64)
    return TriangleMesh(verts, faces, alb, rgh)

def _make_octa_prism(
    center: tuple[float, float, float],
    radius: float,
    height: float,
    n_sides: int,
    albedo: tuple[float, float, float],
    roughness: float,
) -> TriangleMesh:
    cx, cy, cz = center
    ang = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    bot = np.column_stack([cx + radius * np.cos(ang), cy + radius * np.sin(ang), np.full(n_sides, cz)])
    top = np.column_stack([cx + radius * np.cos(ang), cy + radius * np.sin(ang), np.full(n_sides, cz + height)])
    c_bot = np.array([[cx, cy, cz]])
    c_top = np.array([[cx, cy, cz + height]])
    verts = np.vstack([bot, top, c_bot, c_top])
    idx_cb = 2 * n_sides
    idx_ct = 2 * n_sides + 1
    faces = []
    for k in range(n_sides):
        kn = (k + 1) % n_sides
        faces.append([k, kn, n_sides + kn])
        faces.append([k, n_sides + kn, n_sides + k])
        faces.append([idx_cb, kn, k])
        faces.append([idx_ct, n_sides + k, n_sides + kn])
    faces_arr = np.asarray(faces, dtype=np.int32)
    alb = np.tile(np.asarray(albedo, dtype=np.float64), (len(faces_arr), 1))
    rgh = np.full(len(faces_arr), float(roughness), dtype=np.float64)
    return TriangleMesh(verts, faces_arr, alb, rgh)

def merge_meshes(meshes: list[TriangleMesh]) -> TriangleMesh:
    verts, faces, albs, rghs = [], [], [], []
    offset = 0
    for m in meshes:
        verts.append(m.vertices)
        faces.append(m.faces + offset)
        albs.append(m.face_albedo)
        rghs.append(m.face_roughness)
        offset += len(m.vertices)
    return TriangleMesh(
        vertices=np.vstack(verts),
        faces=np.vstack(faces),
        face_albedo=np.vstack(albs),
        face_roughness=np.concatenate(rghs),
    )

def load_obj_mesh(path: Path) -> TriangleMesh:
    verts, faces = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == "f" and len(parts) >= 4:
            idxs = [int(p.split("/")[0]) - 1 for p in parts[1:]]
            for k in range(1, len(idxs) - 1):
                faces.append([idxs[0], idxs[k], idxs[k + 1]])
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int32)
    return TriangleMesh(
        vertices=v_arr,
        faces=f_arr,
        face_albedo=np.full((len(f_arr), 3), 0.65, dtype=np.float64),
        face_roughness=np.full(len(f_arr), 0.5, dtype=np.float64),
    )

def build_scene(cfg: SceneConfig, master_seed: int) -> tuple[TriangleMesh, np.ndarray, np.ndarray]:
    """Return (mesh, landmark_pts_xyz, landmark_rgb)."""
    if cfg.preset == "indoor_loop_room":
        from sim3d.modes import build_indoor_loop_room

        return build_indoor_loop_room(master_seed, cfg.n_landmarks)
    if cfg.preset == "custom_obj" and cfg.mesh_path:
        mesh = load_obj_mesh(Path(cfg.mesh_path))
    elif cfg.preset == "stepped_metal":
        mesh = merge_meshes(
            [
                _make_box((0.0, 0.0, -0.01), (0.36, 0.36, 0.02), (0.45, 0.48, 0.50), 0.85),
                _make_box((0.0, 0.0, 0.025), (0.14, 0.10, 0.05), (0.76, 0.78, 0.82), 0.18),
                _make_box((-0.03, 0.0, 0.065), (0.07, 0.08, 0.03), (0.80, 0.82, 0.85), 0.14),
                _make_octa_prism((0.04, 0.01, 0.05), 0.022, 0.055, 16, (0.72, 0.74, 0.78), 0.12),
            ]
        )
    else:  # calibration_stage
        mesh = merge_meshes(
            [
                _make_box((0.0, 0.0, -0.01), (0.42, 0.42, 0.02), (0.72, 0.70, 0.66), 0.90),
                _make_box((-0.05, -0.03, 0.04), (0.09, 0.08, 0.08), (0.78, 0.32, 0.24), 0.65),
                _make_box((0.05, 0.02, 0.065), (0.07, 0.07, 0.13), (0.24, 0.56, 0.74), 0.50),
                _make_octa_prism((0.0, 0.06, 0.0), 0.035, 0.10, 12, (0.30, 0.68, 0.42), 0.40),
                _make_box((-0.02, 0.02, 0.10), (0.05, 0.04, 0.04), (0.85, 0.72, 0.25), 0.35),
            ]
        )

    rng = make_rng(master_seed, "scene_landmarks", cfg.preset)
    landmarks, lm_rgb = mesh.sample_surface_points(cfg.n_landmarks, rng)
    return mesh, landmarks, lm_rgb

def write_ply_mesh(path: Path, mesh: TriangleMesh) -> None:
    """Write standard ASCII PLY triangle mesh."""
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(mesh.vertices)}",
        "property float x",
        "property float y",
        "property float z",
        f"element face {len(mesh.faces)}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    for v in mesh.vertices:
        lines.append(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for f in mesh.faces:
        lines.append(f"3 {int(f[0])} {int(f[1])} {int(f[2])}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def write_ply_points(path: Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    """Write standard ASCII PLY point cloud."""
    has_c = colors is not None
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(points)}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_c:
        lines.extend(["property uchar red", "property uchar green", "property uchar blue"])
    lines.append("end_header")
    for idx, p in enumerate(points):
        if has_c and colors is not None:
            rgb = np.clip(np.round(colors[idx] * 255.0), 0, 255).astype(int)
            lines.append(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {rgb[0]} {rgb[1]} {rgb[2]}")
        else:
            lines.append(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

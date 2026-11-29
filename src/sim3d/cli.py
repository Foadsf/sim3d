"""Pure non-interactive CLI orchestrator emitting deterministic JSON to stdout."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np

from sim3d.config import (
    CameraSpec,
    ExperimentConfig,
    OisSpec,
    config_hash,
    expand_sweep_config,
    load_experiment_config,
)
from sim3d.eval_oracle import (
    evaluate_loop_closures,
    evaluate_reconstruction,
    evaluate_trajectory,
    evaluate_zoom_intrinsics,
    load_ply_vertices,
)
from sim3d.export import export_experiment
from sim3d.renderers.base import optics_is_variable
from sim3d.renderers import (
    RendererBackend,
    Tier0LandmarkRenderer,
    Tier1CpuRaycaster,
    Tier1MuJoCoRenderer,
    Tier2BlenderRenderer,
)
from sim3d.scene import build_scene
from sim3d.sensors import synthesize_imu
from sim3d.trajectory import OisOscillator, build_trajectory

LOGICAL_CAM_ID = "logical_cam"

def _make_renderer(cfg: ExperimentConfig, mesh, landmarks, traj) -> RendererBackend:
    backends = {
        "tier0_landmarks": Tier0LandmarkRenderer,
        "tier1_cpu": Tier1CpuRaycaster,
        "tier1_mujoco": Tier1MuJoCoRenderer,
        "tier2_blender": Tier2BlenderRenderer,
    }
    if cfg.backend not in backends:
        raise ValueError(f"Unknown backend '{cfg.backend}'. Choose from {sorted(backends)}")
    return backends[cfg.backend](cfg, mesh, landmarks, traj)

def _frame_times(cam: CameraSpec, cfg: ExperimentConfig, traj) -> np.ndarray:
    dt_cam = 1.0 / float(cam.fps)
    t_margin = abs(cam.shutter_offset_s * cfg.faults.inter_cam_desync_scale) + (
        cam.rolling_shutter_s * cfg.faults.rolling_shutter_scale
    )
    t_stop = max(traj.t_start + dt_cam, traj.t_end - t_margin)
    n_frames = max(2, int(np.floor((t_stop - traj.t_start) / dt_cam)) + 1)
    return traj.t_start + np.arange(n_frames, dtype=np.float64) * dt_cam

def _ois_for(cfg: ExperimentConfig, cam: CameraSpec) -> OisOscillator:
    ois_enabled = (
        cfg.faults.ois_enabled_override
        if cfg.faults.ois_enabled_override is not None
        else cam.ois.enabled
    )
    ois_spec = OisSpec(
        enabled=ois_enabled,
        natural_freq_hz=cam.ois.natural_freq_hz,
        damping_ratio=cam.ois.damping_ratio,
        max_stroke_m=cam.ois.max_stroke_m,
        stiffness_coupling=cam.ois.stiffness_coupling,
    )
    return OisOscillator(ois_spec, dt=0.001)

def run_experiment(cfg: ExperimentConfig, output_root: Path) -> dict[str, object]:
    """Execute one complete simulation experiment and write its canonical dataset bundle."""
    traj = build_trajectory(cfg.trajectory, tremor=cfg.tremor, master_seed=cfg.master_seed)
    mesh, landmarks, lm_rgb = build_scene(cfg.scene, cfg.master_seed)
    imu_data = synthesize_imu(traj, cfg.rig.imu, cfg.faults, cfg.master_seed)
    renderer = _make_renderer(cfg, mesh, landmarks, traj)

    streams = {}
    if optics_is_variable(cfg):
        # Variable zoom / lens handoff / focus breathing: ONE logical camera stream whose per-frame
        # intrinsics are resolved by the DynamicOpticsController (physical lens chosen per frame).
        logical = replace(cfg.rig.cameras[0], cam_id=LOGICAL_CAM_ID)
        streams[LOGICAL_CAM_ID] = renderer.render_camera_stream(
            logical, _frame_times(logical, cfg, traj), _ois_for(cfg, logical)
        )
    else:
        for cam in cfg.rig.cameras:
            streams[cam.cam_id] = renderer.render_camera_stream(
                cam, _frame_times(cam, cfg, traj), _ois_for(cfg, cam)
            )

    run_dir = output_root / f"{cfg.name}_{config_hash(cfg)}"
    manifest_path = export_experiment(run_dir, cfg, mesh, landmarks, lm_rgb, traj, imu_data, streams)
    return {
        "name": cfg.name,
        "backend": cfg.backend,
        "config_hash": config_hash(cfg),
        "output_dir": str(run_dir),
        "manifest": str(manifest_path),
    }

def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_experiment_config(args.config)
    res = run_experiment(cfg, args.out)
    print(json.dumps(res, indent=2))
    return 0

def _cmd_sweep(args: argparse.Namespace) -> int:
    configs = expand_sweep_config(args.config)
    results = [run_experiment(c, args.out) for c in configs]
    print(json.dumps({"n_runs": len(results), "runs": results}, indent=2))
    return 0

def _cmd_eval(args: argparse.Namespace) -> int:
    report: dict[str, object] = {}
    if args.gt_traj and args.est_traj:
        report["trajectory"] = evaluate_trajectory(args.est_traj, args.gt_traj)
    if args.gt_ply and args.est_ply:
        report["geometry"] = evaluate_reconstruction(
            load_ply_vertices(args.est_ply),
            load_ply_vertices(args.gt_ply),
        )
    if args.est_intrinsics and args.gt_intrinsics:
        report["zoom_intrinsics"] = evaluate_zoom_intrinsics(args.est_intrinsics, args.gt_intrinsics)
    if args.est_loops and args.gt_loops:
        report["loop_closures"] = evaluate_loop_closures(args.est_loops, args.gt_loops)
    print(json.dumps(report, indent=2))
    return 0

def build_parser() -> argparse.ArgumentParser:
    """Build the sim3d argument parser.

    Extension point: if the module ``sim3d.twin.cli`` exists and defines ``register(subparsers)``,
    it is called so it can add its own subcommand group. A registered subparser should call
    ``set_defaults(func=callable)`` where ``callable(args) -> int`` is the command handler.
    """
    parser = argparse.ArgumentParser(prog="sim3d", description="FLOSS multi-camera 3D scanner simulator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run a single YAML experiment config")
    p_run.add_argument("config", type=Path)
    p_run.add_argument("-o", "--out", type=Path, default=Path("artifacts"))
    p_run.set_defaults(func=_cmd_run)

    p_sweep = sub.add_parser("sweep", help="Execute a Cartesian DOE sweep from YAML")
    p_sweep.add_argument("config", type=Path)
    p_sweep.add_argument("-o", "--out", type=Path, default=Path("artifacts"))
    p_sweep.set_defaults(func=_cmd_sweep)

    p_eval = sub.add_parser("eval", help="Score estimated TUM trajectory and/or PLY mesh against GT")
    p_eval.add_argument("--gt-traj", type=Path)
    p_eval.add_argument("--est-traj", type=Path)
    p_eval.add_argument("--gt-ply", type=Path)
    p_eval.add_argument("--est-ply", type=Path)
    p_eval.add_argument("--gt-intrinsics", type=Path, help="frame_intrinsics_gt.csv")
    p_eval.add_argument("--est-intrinsics", type=Path, help="estimated per-frame intrinsics CSV")
    p_eval.add_argument("--gt-loops", type=Path, help="gt_loop_closures.json")
    p_eval.add_argument("--est-loops", type=Path, help="estimated loop closures JSON")
    p_eval.set_defaults(func=_cmd_eval)

    from sim3d.viz import register as _register_viz

    _register_viz(sub)

    # Optional digital-twin command group (implemented by another subpackage).
    try:
        from sim3d.twin.cli import register as _register_twin
    except ImportError as exc:
        if getattr(exc, "name", None) not in (None, "sim3d.twin", "sim3d.twin.cli"):
            print(f"sim3d: twin subcommands unavailable ({exc})", file=sys.stderr)
    else:
        _register_twin(sub)
    return parser

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))

if __name__ == "__main__":
    sys.exit(main())

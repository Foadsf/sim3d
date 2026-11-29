"""Integration tests: CLI entry points, config round-trip, oracle helpers, optional heavy backends."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from sim3d.config import (
    CameraSpec,
    ExperimentConfig,
    ImuSpec,
    RigConfig,
    SceneConfig,
    TrajectoryConfig,
    config_hash,
    parse_experiment_dict,
)
from sim3d.eval_oracle import evaluate_loop_closures, evaluate_zoom_intrinsics

ROOT = Path(__file__).resolve().parents[1]


def _tiny_cfg(**kw) -> ExperimentConfig:
    cam = CameraSpec("cam0", 48, 36, 40.0, 40.0, 24.0, 18.0, fps=10.0, rolling_shutter_s=0.004)
    return ExperimentConfig(
        name="tiny",
        backend="tier1_cpu",
        master_seed=3,
        rig=RigConfig(name="r", imu=ImuSpec(rate_hz=200.0), cameras=(cam,)),
        trajectory=TrajectoryConfig(duration_s=0.3, n_knots=8),
        scene=SceneConfig(preset="calibration_stage", n_landmarks=40),
        **kw,
    )


def test_python_dash_m_sim3d_runs_a_dataset(tmp_path: Path) -> None:
    """`python -m sim3d run <yaml> -o <dir>` (the __main__ entry) must emit a dataset bundle."""
    import yaml

    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(json.loads(json.dumps(asdict(_tiny_cfg())))), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, "-m", "sim3d", "run", str(cfg_path), "-o", str(out)],
        capture_output=True, text=True, env=env, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    res = json.loads(proc.stdout[proc.stdout.index("{"):])
    ds = Path(res["output_dir"])
    assert (ds / "manifest.json").exists() and (ds / "gt_trajectory.tum").exists()
    assert (ds / "imu0" / "data.csv").exists()
    assert any((ds / "cam0" / "data").glob("*.png"))


def test_cli_help_lists_core_subcommands() -> None:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    proc = subprocess.run([sys.executable, "-m", "sim3d.cli", "--help"], capture_output=True, text=True, env=env, timeout=120)
    assert proc.returncode == 0
    assert "run" in proc.stdout and "eval" in proc.stdout


@pytest.mark.parametrize("cfg_name", ["tremor_and_bad_lighting_sweep", "mono_sfm_zoom", "slam_indoor_loop", "example_dual_cam_sweep"])
def test_example_configs_load_and_round_trip(cfg_name: str) -> None:
    """Every shipped YAML parses, and asdict -> JSON -> parse reproduces the same config hash."""
    from sim3d.config import load_experiment_config

    cfg = load_experiment_config(ROOT / "configs" / f"{cfg_name}.yaml")
    d = json.loads(json.dumps(asdict(cfg)))
    again = parse_experiment_dict(d)
    assert config_hash(again) == config_hash(cfg)


def test_zoom_intrinsics_oracle(tmp_path: Path) -> None:
    gt = tmp_path / "gt.csv"
    est = tmp_path / "est.csv"
    head = "image_id,fx,fy,cx,cy\n"
    gt.write_text(head + "1,100,100,32,24\n2,120,120,32,24\n", encoding="utf-8")
    est.write_text(head + "1,101,101,32.3,24\n2,118.8,118.8,32,24.4\n", encoding="utf-8")
    m = evaluate_zoom_intrinsics(est, gt)
    assert m["n_matched"] == 2
    assert m["fx_rel_max_pct"] == pytest.approx(1.0)
    assert 0.3 < m["pp_rmse_px"] < 0.5
    other = tmp_path / "other.csv"
    other.write_text(head + "9,100,100,32,24\n", encoding="utf-8")
    assert evaluate_zoom_intrinsics(est, other)["n_matched"] == 0


def test_loop_closure_oracle(tmp_path: Path) -> None:
    gt = [{"query_frame_idx": 10, "match_frame_idx": 2}, {"query_frame_idx": 20, "match_frame_idx": 4}]
    est = [{"query_frame_idx": 11, "match_frame_idx": 2}, {"query_frame_idx": 40, "match_frame_idx": 30}]
    pg, pe = tmp_path / "g.json", tmp_path / "e.json"
    pg.write_text(json.dumps(gt), encoding="utf-8")
    pe.write_text(json.dumps(est), encoding="utf-8")
    m = evaluate_loop_closures(pe, pg)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)


def test_lighting_flicker_changes_the_rendered_frames(tmp_path: Path) -> None:
    """Multi-light + AC flicker path must run and differ from the legacy single-light path."""
    from sim3d.cli import run_experiment
    from sim3d.lighting import preset_lighting

    base = _tiny_cfg()
    lit = replace(base, lighting=preset_lighting("eu_led_flicker_indoor"))
    out_a = Path(run_experiment(base, tmp_path / "a")["output_dir"])
    out_b = Path(run_experiment(lit, tmp_path / "b")["output_dir"])
    fa = sorted((out_a / "cam0" / "data").glob("*.png"))[0]
    fb = sorted((out_b / "cam0" / "data").glob("*.png"))[0]
    assert fa.read_bytes() != fb.read_bytes()
    man = json.loads((out_b / "manifest.json").read_text(encoding="utf-8"))
    assert man["config"]["lighting"] is not None


def test_mujoco_backend_optional() -> None:
    pytest.importorskip("mujoco")
    from sim3d.renderers import Tier1MuJoCoRenderer  # noqa: F401


def test_blender_backend_optional() -> None:
    pytest.importorskip("bpy")
    from sim3d.renderers import Tier2BlenderRenderer  # noqa: F401


def test_viz_writes_self_contained_viewer(tmp_path: Path) -> None:
    """`sim3d viz` embeds mesh, trajectory, frames, IMU and (with --scan) aligned metrics in one HTML file."""
    from sim3d.cli import main, run_experiment

    ds = Path(run_experiment(_tiny_cfg(), tmp_path / "sim")["output_dir"])
    # A perfect "scan": GT poses at a few timestamps and the GT landmarks as the cloud.
    scan = tmp_path / "scan"
    scan.mkdir()
    gt_lines = [ln for ln in (ds / "gt_trajectory.tum").read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    (scan / "est_trajectory.tum").write_text("\n".join(gt_lines[::10]) + "\n", encoding="utf-8")
    (scan / "est_reconstruction.ply").write_text((ds / "gt_landmarks.ply").read_text(encoding="utf-8"), encoding="utf-8")
    out = tmp_path / "view.html"
    assert main(["viz", str(ds), "--scan", str(scan), "-o", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    payload = html.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    data = json.loads(payload)
    assert data["streams"]["cam0"] and data["frames"] and data["imu"]["t"]
    assert data["metrics"]["trajectory"]["ate_se3_rmse_mm"] < 1e-3
    assert data["metrics"]["geometry"]["accuracy_mean_mm"] < 5.0
    assert "__DATA__" not in html and "three.module.js" in html

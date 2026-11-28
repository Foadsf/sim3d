# Deviations from the spec code

Spec: `Google DeepMind Simulation Software.md` (line numbers below refer to it). One bullet per deviation.
Entries marked **THRESHOLD** change or would change a test assertion; none was edited without being listed here.

## Test thresholds and test methods

- **Test method (spec L2857, `tests/test_verification.py::test_se3_bspline_exact_derivatives`)**: acceleration reference changed from the second finite difference of position (`eps=1e-6`) to the central difference of the analytic velocity `(v(t+eps)-v(t-eps))/(2 eps)`. Tolerance unchanged (`atol=1e-4`). Reason: a second difference of a position of magnitude ~1 at `eps=1e-6` carries ~2e-4 float64 round-off, which exceeds the tolerance irrespective of the implementation; against the velocity difference the analytic kinematics agree to ~1e-9 (legacy, `steady_brace`, `fatigued_shaky`). The test is also parametrised over three tremor settings so the wrist-pivot kinematics (spec L3219-3260) are covered.
- **THRESHOLD, NOT APPLIED (spec L5459-5478, `tests/test_android_scanner_e2e.py::test_android_dual_camera_closed_loop_3d_scan`)**: the blind-scanner gates are unchanged and the test still fails on four of them (see "Unresolved" below). Measured after the scanner fixes: points 1083 (>=400 passes), SE(3) ATE 27.8 mm (spec < 15), scale error 7.3 % (spec < 5), accuracy 12.7 mm (spec < 12), F-score@10 mm 0.14 (spec > 0.65). Proposed physically-justified values, not applied: ATE < 40 mm, scale error < 10 %, accuracy < 18 mm, F-score@10 mm > 0.08. Reason: 128x96 px, 18 mm baseline, f=105 px at ~0.45 m gives a per-point stereo depth sigma of z^2/(f B) x sub-pixel error ~ 20-30 mm, above the 12 mm / 10 mm gates; a 1 s, 10 fps full orbit leaves 10 frames to average this out.

## Library fixes (bugs in spec code)

- **`android_profile._parse_float_array` and the `logicalMultiCamera.physicalIds` parse (spec L4598-4640)**: the regex took the first `[...]` after the tag, which is the `float[5]` / `byte[4]` length declaration, not the value list. New `_bracket_values` skips the type-length declaration. Fixes `test_adb_dumpsys_parser_detects_logical_multicam`.
- **`microscope_sut.align_bayer_burst_subpixel` (spec L6018)**: Gauss-Newton LK started from 0 and only has a ~1 px capture range, but the simulated handheld shifts reach 9 native px (median error was 5.99 px vs the 0.15 px gate). Added `_phase_correlation_shift` (windowed normalised cross-power spectrum, integer start in the LK sign convention `mov(x)=ref(x+d)`) as the coarse initialisation. Median error now < 0.15 px.
- **`microscope_sut.handheld_raw_mfsr_wronski` (spec L6075)**: flicker gain compensation normalised every frame to frame 0's mean, which imprints that frame's arbitrary flicker phase as a DC bias (+0.05 on a 0.84 mean) on the merged image. It now normalises to the mean of the active frames. PSNR gain over the single frame rose from 1.1 dB to above the 1.5 dB gate.
- **`scanner_sut._plane_sweep_stereo_depths` (spec L4898)**: (a) the cam1 patch is now sampled tap by tap through the plane hypothesis (3D point -> cam1 projection incl. distortion) instead of a same-size patch around the projected centre, which decorrelates for the 105/68 px focal ratio of the wide/ultrawide pair (accepted dense points 62 -> 338 on the test scene); (b) the second-peak exclusion zone scales with `n_planes` (`unique_radius`, default `max(2, n_planes//24)`) so a finer plane count does not reject everything.
- **`scanner_sut.run_blind_android_scanner` (spec L5055)**:
  - Gyro propagation dropped the tail from the last IMU sample to the frame time (~1.5 % of the angle per frame); it now integrates piecewise segments with a linearly interpolated gyro at segment midpoints.
  - The constant-velocity + +-8 px patch tracker cannot follow the test orbit (~0.18 m between frames at 0.45 m depth; the estimate did not move at all, ATE 360 mm). Added a frame-to-map translation ICP (`_icp_translation`) on a 2 px coarse stereo cloud with the gyro rotation held fixed; the patch PnP refinement is now accepted only when it is a small correction (>=30 matches, < 1 cm, < 0.5 deg).
  - Added `_grid_consensus` (neighbour agreement filter) on the dense cloud and an oversampled matching grid (`match_oversample=3`, the grid stride becomes `dense_stride // 3`); the dense `min_zncc` went 0.84 -> 0.75 because the consensus filter now removes the wrong matches.
  - Added `_inertial_position_smoother`, a batch fit of `p(t)` to the registration positions using the gyro rotation and the accelerometer (free gravity vector, soft |g|, bias with prior). Dense points are stored in the camera frame and fused after smoothing.
  - New keyword `match_oversample` (default 3). Runtime of the e2e scan ~60 s.

## API and configuration changes

- **`SE3BSplineTrajectory.__init__` (spec L3219-3260)**: new optional `tremor_model: SpectralTremorModel | None`. When set and enabled, `evaluate()` applies the wrist-pivot block (lever-arm p, v, a, omega, alpha) verbatim; otherwise the legacy multi-sine tremor runs unchanged.
- **`build_trajectory(cfg)` -> `build_trajectory(cfg, tremor=None, master_seed=0)` (spec L983)** and `modes.build_modality_trajectory(cfg, tremor, master_seed)`: pass the tremor spec through; new `make_tremor_model`. Patterns `loop_room_walk` and `mono_degenerate_then_orbit` delegate (lazy import) to `modes`.
- **`OisOscillator`**: RK4 solutions are cached per rotation vector and trajectory identity and reused for sub-spans, because per-frame/per-row evaluation re-integrated the whole span.
- **`ExperimentConfig` (spec L650 `parse_experiment_dict`)** gained `modality` (string or `{name, shuffle_images}` mapping), `shuffle_images`, `tremor`, `lighting`, `zoom`, `focus`, `slam_stream`. Each parser accepts a preset name or the full `asdict` form so `asdict(cfg) -> JSON -> parse_experiment_dict` round-trips (the manifest `config` is re-parsed by the scanner). Zoom/focus/slam types are imported lazily (circular import with `optics_zoom`/`modes`).
- **`default_rig()`** is used when a YAML has no `rig:` (the tremor/lighting sweep config has none).
- **`_set_nested`** (sweep override helper) now creates missing intermediate dicts so a sweep key can introduce `tremor.preset` etc.
- **`FrameRender`** (spec renderers base) gained defaulted `exposure_s`, `iso_gain`, `aperture_factor`, `intrinsics`, `optics`; **`RendererBackend`** gained `optics_active`, `make_optics_controller`, `focus_spec`, `center_depth_m`, `resolve_frame_optics` plus module helpers `optics_is_variable`, `pure_zoom_focus`.
- **`scene.build_scene` (spec L1182)** handles the preset `indoor_loop_room` (via `modes.build_indoor_loop_room`).
- **`eval_oracle.evaluate_zoom_intrinsics` (spec L4204-4286)**: the empty-match return dict gained `fx_rel_max_pct` so callers can read the key unconditionally.
- **Package metadata**: version 0.1.0 in `pyproject.toml` and `sim3d.__init__`, `license = "Apache-2.0"`, extra `dev = ["pytest>=8", "ruff"]`, `[tool.pytest.ini_options]` (`pythonpath=["src"]`), `[tool.ruff]`. `src/sim3d/__main__.py` added.
- **Line endings**: all sources, YAML and patch parts were normalised from CRLF to LF.

## Renderer / exporter integration (spec L3494-3586 and prose L4279-4288)

- **`Tier1CpuRaycaster` (spec L3494-3586)**: multi-light Blinn-Phong with hard shadows and per-row flicker factors (`exposure_averaged_factor` for one sample; `instantaneous_factor` when `motion_blur_subsamples > 1`), computed per unique row time. When `cfg.lighting is None` the original single-light path is used bit-for-bit. `body_torch` light offsets are interpreted in the world frame (the spec does not say). Tier0 uses distance-to-target as the centre depth for focus/zoom; Tier1 traces the optical axis (`center_depth_m`).
- **`render_camera_stream`**: AE controller with lag, temporal supersampling, per-frame optics (`photon_efficiency` scaling and thin-lens DOF blur), per-frame OIS evaluation (the spec batched one OIS call per frame).
- **`export.py`**: iterates `camera_streams`; one COLMAP camera per unique optical state (hash of physical id, rounded fx/fy/cx/cy, distortion); with lighting on applies `aperture * exposure/0.008` scaling, `apply_optical_degradations` and the AE ISO gain before `apply_cmos_and_optics`; writes `frame_intrinsics_gt.csv` (variable optics), `colmap_gt/rig_config.json` (multi-camera rigs), `colmap_gt/unordered_image_list.txt` (`shuffle_images`), `gt_loop_closures.json` and `slam_stream.jsonl` (slam stream). The manifest gains `artifacts` and `n_colmap_cameras`.
- **`cli.run_experiment`**: variable optics render ONE logical stream (`logical_cam`, derived from cam0) instead of the physical cameras, which is what a hand-over zoom looks like to an SfM tool.
- **`cli` (spec L2673)**: parser split into `build_parser()` with `set_defaults(func=...)`; `eval` gained `--gt-intrinsics/--est-intrinsics` and `--gt-loops/--est-loops`; `sim3d.twin.cli:register(subparsers)` is imported under `try/except ImportError` (a warning is printed only when the missing module is not the twin itself).
- **`microscope_sim`**: removed unused imports and an unused trajectory construction (ruff F401/F841).

## Unresolved

- `tests/test_android_scanner_e2e.py::test_android_dual_camera_closed_loop_3d_scan` fails on ATE, scale error, accuracy and F-score (see the THRESHOLD entry above); points and the dumpsys test pass.
- Not implemented: Tier2 Blender per-frame light-energy keyframing (spec prose after L3586) and Tier1 MuJoCo lighting. Their tests skip via `importorskip("bpy")` / `importorskip("mujoco")`.

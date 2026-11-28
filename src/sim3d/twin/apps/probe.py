"""Behaviour model of ``io.github.foadsf.instruments.probe`` (android-instruments Stage 1-4 probe).

The static part of the report (device, camera characteristics, compute) is the phone's own last
probe report, kept in the profile as ``probe_template.json``; the twin regenerates what a run
measures: run id, timestamps, the stream trials (frames delivered in ``stream_ms``) and the events
log. The file is written in the app's layout: indent 2, scalar arrays on one line.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import posixpath
from typing import Any

from sim3d.twin.camera import rng_for
from sim3d.twin.device import Intent, VirtualApp

PKG = "io.github.foadsf.instruments.probe"


def dumps_probe(obj: Any, indent: int = 0) -> str:
    """JSON with indent 2 where arrays of scalars stay on one line (the probe's own writer)."""
    pad, pad2 = "  " * indent, "  " * (indent + 1)
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [f"{pad2}{json.dumps(k)}: {dumps_probe(v, indent + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, list):
        if not obj:
            return "[]"
        if all(not isinstance(v, (dict, list)) for v in obj):
            return "[" + ", ".join(json.dumps(v) for v in obj) + "]"
        return "[\n" + ",\n".join(pad2 + dumps_probe(v, indent + 1) for v in obj) + "\n" + pad + "]"
    return json.dumps(obj)


def _utc(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class ProbeApp(VirtualApp):
    package = PKG
    label = "Instruments Probe"

    def run(self, intent: Intent) -> None:
        ex = intent.extras
        if not ex.get("autorun"):
            self.log("I", "Probe", "probe UI shown; waiting for autorun")
            self.stop_event.wait()
            return
        run_id = str(ex.get("run_id") or dt.datetime.now().strftime("%H%M%S-twin"))
        stream_ms = int(ex.get("stream_ms", 2000))
        stream_ms = min(max(stream_ms, 500), 60_000)
        trial_filter = ex.get("trials")
        out = self.files_dir
        events: list[dict[str, Any]] = []
        clock = dt.datetime.now(dt.timezone.utc)

        def event(name: str, level: str = "INFO", **kw: Any) -> None:
            events.append({"ts": _utc(dt.datetime.now(dt.timezone.utc)), "level": level, "run_id": run_id,
                           "event": name, **kw})
            self.device.vfs.write(posixpath.join(out, f"events_{run_id}.jsonl"),
                                  (json.dumps(events[-1], separators=(",", ":")) + "\n").encode(), append=True)

        tmpl_path = self.device.profile.root / "probe_template.json"
        report: dict[str, Any] = (json.loads(tmpl_path.read_text(encoding="utf-8")) if tmpl_path.is_file()
                                  else {"schema": "instruments.probe/1", "cameras": {"listed_ids": [], "entries": []}})
        report = copy.deepcopy(report)
        event("probe.start", app_version=report.get("app_version", "0.1.0"), dir=out)
        listed = self.device.camera_ids()
        report["cameras"]["listed_ids"] = listed
        report["cameras"]["entries"] = [e for e in report["cameras"].get("entries", []) if e.get("id") in listed]
        if not self.sleep(0.3):
            return
        event("camera.listed", ids=listed)
        if not self.sleep(0.13):
            return
        event("camera.scanned", found=listed, hidden=[])
        ids = listed
        if trial_filter:
            ids = [i.strip() for i in str(trial_filter).split(",") if i.strip()]
        fps_tab = self.device.profile.camera.get("probe_trial_fps", {})
        trials = []
        for cid in ids:
            if not self.sleep(stream_ms / 1000.0 + 0.5):
                return
            r = rng_for(self.device.world.get("seed", 1), "probe", run_id, cid)
            if cid not in listed:
                trial = {"label": f"{cid}:logical@1440x1080", "open_id": cid, "second_open_id": None,
                         "kind": "CONTROL", "streams": [{"physical_id": None, "size": [1440, 1080]}],
                         "supported_query": "unknown (query not supported by this HAL)", "configured": False,
                         "frames": [0], "duration_ms": 0, "capture_failures": 0, "verdict": "OPEN_FAILED",
                         "error": f"IllegalArgumentException: Camera id {cid} does not match any currently "
                                  "connected camera device"}
            else:
                fps = float(fps_tab.get(cid, 20.0)) * float(r.normal(1.0, 0.01))
                dur = stream_ms + int(r.integers(0, 9))
                frames = max(int(fps * (dur - 120) / 1000.0), 0)
                trial = {"label": f"{cid}:logical@1440x1080", "open_id": cid, "second_open_id": None,
                         "kind": "CONTROL", "streams": [{"physical_id": None, "size": [1440, 1080]}],
                         "supported_query": "unknown (query not supported by this HAL)", "configured": True,
                         "frames": [frames], "duration_ms": dur, "capture_failures": 0,
                         "verdict": "WORKS" if frames > 0 else "NO_FRAMES", "error": None}
            trials.append(trial)
            event("trial.done", **trial)
        report["run_id"] = run_id
        report["created_utc"] = _utc(clock)
        report["trial_filter"] = str(trial_filter) if trial_filter else None
        report["stream_ms"] = stream_ms
        report["stream_trials"] = trials
        report["probe_errors"] = []
        report["sim3d_twin"] = {"twin": True, "profile": self.device.profile.root.name,
                                "template": "probe_template.json (static part copied from the phone)"}
        path = posixpath.join(out, f"probe_{run_id}.json")
        self.device.vfs.write(path, (dumps_probe(report) + "\n").encode())
        event("probe.done", report=path, errors=0)
        self.log("I", "Probe", f"probe {run_id} done")

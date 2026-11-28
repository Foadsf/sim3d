"""Streams sim3d causal sensor packets + PNG frames over TCP (`adb reverse`) to an Android app
and collects the phone's live reconstructed trajectory & point cloud for oracle grading."""

from __future__ import annotations

import base64
import json
import socket
import time
from pathlib import Path

def serve_dataset_to_android(
    dataset_dir: Path,
    host: str = "127.0.0.1",
    port: int = 19780,
    realtime_scale: float = 1.0,
) -> dict[str, object]:
    """Stream `stream_packets.jsonl` to a connected Android scanner client over TCP."""
    stream_path = dataset_dir / "stream_packets.jsonl"
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))

    with socket.create_server((host, port), reuse_address=True) as srv:
        conn, addr = srv.accept()
        with conn:
            fh_w = conn.makefile("w", encoding="utf-8", newline="\n")
            fh_r = conn.makefile("r", encoding="utf-8")

            # 1. Send static rig calibration header (no ground truth fields)
            fh_w.write(json.dumps({"type": "rig_init", "rig": manifest["config"]["rig"]}) + "\n")
            fh_w.flush()

            # 2. Stream causal IMU & multi-camera PNG packets
            t0_sim_ns: int | None = None
            t0_wall = time.perf_counter()
            n_sent = 0
            for line in stream_path.read_text(encoding="utf-8").splitlines():
                pkt = json.loads(line)
                if realtime_scale > 0.0:
                    arr_ns = int(pkt["t_arrival_ns"])
                    if t0_sim_ns is None:
                        t0_sim_ns = arr_ns
                    target_wall = t0_wall + ((arr_ns - t0_sim_ns) * 1e-9) / realtime_scale
                    sleep_s = target_wall - time.perf_counter()
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)

                if pkt["type"] == "frame":
                    img_bytes = (dataset_dir / pkt["image_relpath"]).read_bytes()
                    pkt["png_b64"] = base64.b64encode(img_bytes).decode("ascii")

                fh_w.write(json.dumps(pkt, separators=(",", ":")) + "\n")
                fh_w.flush()
                n_sent += 1

            # 3. Signal end-of-scan and read back Android device's reconstructed results
            fh_w.write(json.dumps({"type": "eos"}) + "\n")
            fh_w.flush()
            result_line = fh_r.readline()
            return {
                "client_addr": f"{addr[0]}:{addr[1]}",
                "packets_streamed": n_sent,
                "android_response": json.loads(result_line) if result_line else {},
            }

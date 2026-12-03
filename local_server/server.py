"""Local-tier AI server (runs on the nearby computer, e.g. the MacBook).

Does the same perception work as the Pi, with a bigger model: receives a JPEG
camera frame, returns the depth (disparity) image. The Pi keeps doing floor
calibration, clearance and navigation, so both tiers feed the same navigator.

    ./local_server/run.sh                      # announces itself to the Pi at 10.42.0.1:8000
    ./local_server/run.sh --pi 192.168.1.20:8000
    ./local_server/run.sh --cpu                # skip CoreML (debugging)

Protocol (also used by a future Cloud server; see docs/local-server.md):
    GET  /health        -> {"ok", "name", "tier", "tasks": {"depth": model_id}, "infer_ms", ...}
    POST /infer/depth   body = JPEG bytes
                        -> {"ok", "task", "model", "shape": [h, w], "dtype": "float16",
                            "disparity": base64, "infer_ms", "server_ms"}
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference.edge_depth import EdgeDepth  # noqa: E402

PROTOCOL_VERSION = 1
OUT_W, OUT_H = 160, 120  # disparity sent back; the Pi's clearance scan runs at this size

p = argparse.ArgumentParser(description="Local-tier AI server for the UGV")
p.add_argument("--pi", default="10.42.0.1:8000", help="Pi dashboard host:port to announce to ('' = don't)")
p.add_argument("--port", type=int, default=8500)
p.add_argument("--depth-model", default="models/depth_anything_v2_base_392.onnx")
p.add_argument("--imgsz", type=int, default=392, help="must match the fixed input size of the model")
p.add_argument("--cpu", action="store_true", help="CPU only (no CoreML)")
args = p.parse_args()

COREML = ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"})
depth = EdgeDepth(
    model_name=ROOT / args.depth_model if not Path(args.depth_model).is_absolute() else args.depth_model,
    imgsz=args.imgsz,
    providers=["CPUExecutionProvider"] if args.cpu else [COREML, "CPUExecutionProvider"],
    threads=None,
)
logging.getLogger("werkzeug").setLevel(logging.WARNING)  # one line per frame is too noisy
infer_lock = threading.Lock()
stats = {"count": 0, "infer_ms": None, "last_request": None, "started": time.time()}
app = Flask(__name__)


def _ema(old, new, a=0.3):
    return new if old is None else old + a * (new - old)


@app.get("/health")
def health():
    return jsonify(
        ok=depth.ready,
        version=PROTOCOL_VERSION,
        tier="local",
        name=socket.gethostname(),
        tasks={"depth": depth.model_id},
        infer_ms=None if stats["infer_ms"] is None else round(stats["infer_ms"], 1),
        busy=infer_lock.locked(),
        count=stats["count"],
        uptime_s=round(time.time() - stats["started"]),
        error=depth.error,
    )


@app.post("/infer/depth")
def infer_depth():
    t0 = time.perf_counter()
    buf = np.frombuffer(request.get_data(), dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    if frame is None:
        return jsonify(ok=False, error="body must be a JPEG image"), 400
    with infer_lock:
        t1 = time.perf_counter()
        disp = depth.disparity(frame)
        infer_ms = (time.perf_counter() - t1) * 1000.0
    if disp is None:
        return jsonify(ok=False, error=depth.error or "depth failed"), 500
    small = cv2.resize(disp, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA).astype(np.float16)
    stats["count"] += 1
    stats["infer_ms"] = _ema(stats["infer_ms"], infer_ms)
    stats["last_request"] = time.time()
    return jsonify(
        ok=True,
        task="depth",
        model=depth.model_id,
        shape=[OUT_H, OUT_W],
        dtype="float16",
        disparity=base64.b64encode(small.tobytes()).decode("ascii"),
        infer_ms=round(infer_ms, 1),
        server_ms=round((time.perf_counter() - t0) * 1000.0, 1),
    )


def announce():
    """Tell the Pi where this server is, every 2 s (the Pi forgets it after ~6 s of silence)."""
    url = f"http://{args.pi}/api/local/hello"
    registered = None
    while True:
        body = json.dumps({
            "port": args.port,
            "name": socket.gethostname(),
            "version": PROTOCOL_VERSION,
            "tasks": {"depth": depth.model_id},
            "infer_ms": stats["infer_ms"],
        }).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=1.5) as r:
                ok = r.status == 200
        except Exception:
            ok = False
        if ok != registered:
            print(f"[local] {'registered with Pi at ' + args.pi if ok else 'Pi not reachable at ' + args.pi + ' (retrying)'}",
                  flush=True)
            registered = ok
        time.sleep(2.0)


def main():
    print(f"[local] loading {depth.model_name} ({'CPU' if args.cpu else 'CoreML'})…", flush=True)
    if not depth.load():
        sys.exit(f"[local] model failed to load: {depth.error}\n        run ./local_server/setup_mac.sh first")
    warm = np.full((480, 640, 3), 128, np.uint8)
    for _ in range(3):
        t = time.perf_counter()
        depth.disparity(warm)
    print(f"[local] depth ready: {depth.model_id}, {(time.perf_counter() - t) * 1000:.0f} ms per frame", flush=True)
    if args.pi:
        threading.Thread(target=announce, daemon=True).start()
    print(f"[local] serving on port {args.port}", flush=True)
    app.run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    main()

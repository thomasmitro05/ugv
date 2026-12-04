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
    POST /logs/upload?name=<segment>.tar.gz   header X-SHA256, body = the file
                        -> {"ok", "sha256"}; unpacked to local_server/logs/runs/<date>/<segment>/
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import logging.handlers
import shutil
import socket
import sys
import tarfile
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
from ugv_log import NAME_RE  # noqa: E402

PROTOCOL_VERSION = 1
OUT_W, OUT_H = 160, 120  # disparity sent back; the Pi's clearance scan runs at this size
LOG_DIR = ROOT / "local_server" / "logs"
RUNS_DIR = LOG_DIR / "runs"
MAX_UPLOAD = 200 << 20

p = argparse.ArgumentParser(description="Local-tier AI server for the UGV")
p.add_argument("--pi", default="10.42.0.1:8000", help="Pi dashboard host:port to announce to ('' = don't)")
p.add_argument("--port", type=int, default=8500)
p.add_argument("--depth-model", default="models/depth_anything_v2_base_392.onnx")
p.add_argument("--imgsz", type=int, default=392, help="must match the fixed input size of the model")
p.add_argument("--cpu", action="store_true", help="CPU only (no CoreML)")
args = p.parse_args()

# Compiling for CoreML takes ~80 s; the cache (~1.6 GB, safe to delete) cuts later starts to ~25 s
COREML_CACHE = Path.home() / "Library" / "Caches" / "ugv-coreml"
COREML = ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU",
                                      "ModelCacheDirectory": str(COREML_CACHE)})
depth = EdgeDepth(
    model_name=ROOT / args.depth_model if not Path(args.depth_model).is_absolute() else args.depth_model,
    imgsz=args.imgsz,
    providers=["CPUExecutionProvider"] if args.cpu else [COREML, "CPUExecutionProvider"],
    threads=None,
)
LOG_DIR.mkdir(parents=True, exist_ok=True)
_fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
_console = logging.StreamHandler(sys.stdout)
_console.setFormatter(_fmt)
_file = logging.handlers.RotatingFileHandler(LOG_DIR / "server.log", maxBytes=1 << 20, backupCount=3)
_file.setFormatter(_fmt)
logging.basicConfig(level=logging.INFO, handlers=[_console, _file])
logging.getLogger("werkzeug").setLevel(logging.WARNING)  # one line per frame is too noisy
log = logging.getLogger("local")
infer_lock = threading.Lock()
stats = {"count": 0, "infer_ms": None, "last_request": None, "started": time.time(), "logs_received": 0}
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD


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


@app.post("/logs/upload")
def logs_upload():
    """One packed log segment from the Pi. The Pi deletes its copy only when the
    returned sha256 matches, so a cut-off upload is simply retried later."""
    name = request.args.get("name", "")
    if not NAME_RE.match(name):
        return jsonify(ok=False, error="bad name"), 400
    data = request.get_data()
    if not data:
        return jsonify(ok=False, error="empty file"), 400
    digest = hashlib.sha256(data).hexdigest()
    if digest != request.headers.get("X-SHA256"):
        return jsonify(ok=False, error="checksum mismatch"), 400
    seg = name[: -len(".tar.gz")]
    day = seg[:8] if seg[:8].isdigit() else time.strftime("%Y%m%d")
    dest = RUNS_DIR / day / seg
    tmp = dest.with_name(seg + ".part")
    try:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            members = [m for m in tar.getmembers() if m.isfile()]
            if not members:
                raise tarfile.ReadError("empty file")
            tar.extractall(tmp, members=members, filter="data")
        shutil.rmtree(dest, ignore_errors=True)
        tmp.rename(dest)
    except (OSError, tarfile.TarError) as e:
        shutil.rmtree(tmp, ignore_errors=True)
        log.warning("log upload %s failed: %s", name, e)
        return jsonify(ok=False, error=f"unpack failed: {e}"[:200]), 500
    stats["logs_received"] += 1
    log.info("received log %s (%.1f MB)", seg, len(data) / (1 << 20))
    return jsonify(ok=True, sha256=digest, path=str(dest))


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
            if ok:
                log.info("registered with Pi at %s", args.pi)
            else:
                log.warning("Pi not reachable at %s (retrying)", args.pi)
            registered = ok
        time.sleep(2.0)


def main():
    log.info("loading %s (%s)…", depth.model_name, "CPU" if args.cpu else "CoreML")
    if not depth.load():
        log.error("model failed to load: %s — run ./local_server/setup_mac.sh first", depth.error)
        sys.exit(1)
    warm = np.full((480, 640, 3), 128, np.uint8)
    for _ in range(3):
        t = time.perf_counter()
        depth.disparity(warm)
    log.info("depth ready: %s, %.0f ms per frame", depth.model_id, (time.perf_counter() - t) * 1000)
    if args.pi:
        threading.Thread(target=announce, daemon=True).start()
    log.info("serving on port %d; Pi logs are saved to %s", args.port, RUNS_DIR)
    app.run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    main()

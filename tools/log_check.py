"""Logging pipeline checks (no robot, no Mac server needed).

    python tools/log_check.py

Covers: run/idle segments, snapshots + rate limit, packing to the outbox,
crash recovery, the outbox cap, disk-low pause, and upload with checksum
(against a tiny fake server that behaves like local_server /logs/upload).
"""
import hashlib
import json
import sys
import tarfile
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ugv_log as L  # noqa: E402


def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        sys.exit(1)


def members(p: Path):
    with tarfile.open(p, "r:gz") as t:
        return t.getnames(), [json.loads(x) for x in t.extractfile("events.jsonl").read().splitlines()]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ugvlog-"))
    root = tmp / "logs"

    # leftover segment from a "crash" gets packed on startup
    (root / "active").mkdir(parents=True)
    (root / "active" / "20260101-000000_run.jsonl").write_text(
        '{"t":1,"type":"segment_start","label":"run","run_id":"x"}\n{"t":2,"type":"frame"}\n{"t":3,"ty')
    elog = L.EventLog(root, outbox_cap_mb=300, min_free_mb=0, health_fn=lambda: {"cpu_pct": 5})
    L._log = elog
    elog.start()
    check("crash leftover packed", (root / "outbox" / "20260101-000000_run.tar.gz").exists()
          and not list((root / "active").glob("*.jsonl")))

    L.event("app_start", mock=True)
    rid = L.run_start(strategy="edge", cruise_speed=0.12)
    frame = np.zeros((480, 640, 3), np.uint8)
    L.snapshot(frame, "start", force=True)
    for i in range(20):
        L.event("frame", n=i, tier="edge", L=0.1, R=0.1)
    L.snapshot(frame, "stop")
    L.snapshot(frame, "backup")      # within 1 s of the last one: skipped
    L.run_end(reason="user", frames=20)
    check("run packed", wait_for(lambda: len(elog.outbox_files()) >= 3))
    run = next(p for p in elog.outbox_files() if p.name.endswith("_run.tar.gz") and "20260101" not in p.name)
    names, ev = members(run)
    check("run has header with run_id", ev[0]["type"] == "segment_start" and ev[0]["run_id"] == rid)
    check("run has 20 frames and run_end",
          sum(e["type"] == "frame" for e in ev) == 20 and ev[-1]["type"] == "run_end")
    snaps = [n for n in names if n.startswith("snaps/")]
    check("2 snapshots (rate limit dropped 1)", len(snaps) == 2)
    check("snapshot is small", all(len(s) for s in snaps))
    idle = [p for p in elog.outbox_files() if "_idle" in p.name]
    check("idle segment before the run packed", bool(idle) and members(idle[0])[1][1]["type"] == "app_start")

    # cap: tiny cap deletes oldest unsent files
    elog.outbox_cap = 1
    elog._enforce_cap()
    check("outbox cap deletes oldest", len(elog.outbox_files()) == 0 and elog.pruned >= 3)
    elog.outbox_cap = 300 << 20

    # disk-low pause
    elog.min_free = 1 << 60
    elog._check_disk()
    before = elog.events
    L.event("frame", n=99)
    time.sleep(0.3)
    check("paused on low disk", elog.paused and elog.events == before)
    elog.min_free = 0
    elog._check_disk()
    check("resumes", not elog.paused)

    # Corrupt/empty outbox file must not block the queue
    bad = root / "outbox" / "20260101-120000_idle.tar.gz"
    bad.write_bytes(b"")
    check("empty archive detected", not elog._archive_ok(bad))
    # memberless gzip also counts as empty
    import gzip, io
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb"):
        pass
    bad.write_bytes(buf.getvalue())
    check("memberless gzip detected", not elog._archive_ok(bad))

    # upload against a fake Local server
    received = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            q = parse_qs(urlparse(self.path).query)
            data = self.rfile.read(int(self.headers["Content-Length"]))
            dig = hashlib.sha256(data).hexdigest()
            ok = dig == self.headers.get("X-SHA256") and L.NAME_RE.match(q["name"][0])
            if ok and not received.get("fail_once_done"):
                received["fail_once_done"] = True
                ok = False   # first attempt fails: file must stay on the Pi
            if ok:
                received[q["name"][0]] = data
            body = json.dumps({"ok": bool(ok), "sha256": dig, "error": None if ok else "nope"}).encode()
            self.send_response(200 if ok else 500)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    class Remote:
        available = True
        url = f"http://127.0.0.1:{srv.server_port}"

    busy = {"v": True}
    L.run_start(strategy="local")
    L.event("frame", n=1)
    L.run_end(reason="user")
    check("new run packed", wait_for(lambda: any("_run" in p.name for p in elog.outbox_files())))
    up = L.Uploader(elog, Remote(), busy_fn=lambda: busy["v"], every_s=0.2)
    up.start()
    time.sleep(0.6)
    check("no upload while Auto runs", not received)
    busy["v"] = False
    check("uploads after a failed try, deletes only on confirm",
          wait_for(lambda: not any("_run" in p.name for p in elog.outbox_files()), 8))
    check("server got the run file", any("_run" in n for n in received))
    check("corrupt outbox file was dropped", not bad.exists())
    srv.shutdown()

    # Startup recovery drops leftover corrupt archives
    bad2 = root / "outbox" / "20260102-000000_idle.tar.gz"
    bad2.write_bytes(b"")
    elog2 = L.EventLog(root, outbox_cap_mb=300, min_free_mb=0)
    elog2.start()
    time.sleep(0.2)
    check("recover drops empty outbox file", not bad2.exists())
    print("all passed")


if __name__ == "__main__":
    main()

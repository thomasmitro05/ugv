"""Structured logging for the robot (runs on the Pi).

Every event is one JSON line: {"t": wall time, "type": ..., ...data}. Lines go to
a *segment* file under logs/active/: one segment per Auto run ("run"), and
rolling "idle" segments in between (manual driving, calibration, health).
Snapshots (small annotated JPEGs) are stored next to their segment.

A closed segment is packed into logs/outbox/<name>.tar.gz. When the Local
server is connected and Auto isn't running, the uploader sends outbox files to
the Mac and deletes each one only after the Mac confirms its SHA-256.
The outbox is capped (oldest deleted first) and logging pauses when free disk
gets low, so the Pi can't fill up.

Writing happens on a background thread through a bounded queue; when the
queue is full events are dropped and counted. Logging never blocks or raises
into the control loop. If start() was never called, every call is a no-op
(so tools and tests can import modules that log).

    import ugv_log
    ugv_log.event("estop", source="dashboard")
    ugv_log.snapshot(small_bgr_frame, "backup")
    log = ugv_log.get("ugv.camera"); log.warning("camera lost")   # also becomes an event
"""
from __future__ import annotations

import hashlib
import http.client
import json
import logging
import logging.handlers
import os
import queue
import re
import shutil
import tarfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote, urlparse

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

ROOT = Path(__file__).resolve().parent
NAME_RE = re.compile(r"^[\w.-]+\.tar\.gz$")

IDLE_ROTATE_S = 30 * 60        # roll idle segments every 30 min
MAX_SEGMENT_BYTES = 50 << 20   # roll any segment past 50 MB
HEALTH_EVERY_S = 5.0
DISK_CHECK_S = 10.0
SNAP_WIDTH = 320
SNAP_QUALITY = 70
SNAP_MIN_GAP_S = 1.0


def get(name: str) -> logging.Logger:
    return logging.getLogger(name)


def _size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


class _EventHandler(logging.Handler):
    """WARNING+ from Python logging also goes into the event stream."""

    def emit(self, record: logging.LogRecord):
        if record.name.startswith("ugv.log"):
            return  # avoid loops from the logger's own warnings
        data = {"level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        if record.exc_info:
            data["exc"] = "".join(traceback.format_exception(*record.exc_info))[-2000:]
        event("log", **data)


class EventLog:
    def __init__(self, root: Path, outbox_cap_mb: float = 300, min_free_mb: float = 1000,
                 health_fn: Optional[Callable[[], dict]] = None):
        self.root = Path(root)
        self.active_dir = self.root / "active"
        self.outbox = self.root / "outbox"
        self.outbox_cap = int(outbox_cap_mb * (1 << 20))
        self.min_free = int(min_free_mb * (1 << 20))
        self.health_fn = health_fn
        self.q: queue.Queue = queue.Queue(maxsize=5000)
        self.dropped = 0
        self.events = 0
        self.snapshots = 0
        self.pruned = 0
        self.paused = False          # disk low
        self.disk_free_mb: Optional[float] = None
        self.run_id: Optional[str] = None
        self._seg_name: Optional[str] = None
        self._seg_file = None
        self._seg_t = 0.0
        self._seg_bytes = 0
        self._last_snap = 0.0
        self._lock = threading.Lock()
        self.log = logging.getLogger("ugv.log")

    # ---- public (any thread) --------------------------------------------
    def put(self, item: tuple):
        try:
            self.q.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def snapshot_due(self) -> bool:
        now = time.monotonic()
        if now - self._last_snap < SNAP_MIN_GAP_S or self.paused:
            return False
        self._last_snap = now
        return True

    def status(self) -> dict[str, Any]:
        files = self.outbox_files()
        return {
            "segment": self._seg_name,
            "run_id": self.run_id,
            "events": self.events,
            "snapshots": self.snapshots,
            "dropped": self.dropped,
            "paused": self.paused,
            "disk_free_mb": self.disk_free_mb,
            "outbox_files": len(files),
            "outbox_mb": round(sum(_size(f) for f in files) / (1 << 20), 2),
            "outbox_pruned": self.pruned,
        }

    def outbox_files(self) -> list[Path]:
        try:
            return sorted(p for p in self.outbox.glob("*.tar.gz") if p.is_file())
        except OSError:
            return []

    # ---- writer thread ----------------------------------------------------
    def start(self):
        self.active_dir.mkdir(parents=True, exist_ok=True)
        self.outbox.mkdir(parents=True, exist_ok=True)
        self._recover()
        self._check_disk()
        threading.Thread(target=self._writer, name="ugv-log-writer", daemon=True).start()
        threading.Thread(target=self._ticker, name="ugv-log-ticker", daemon=True).start()

    def _recover(self):
        """Segments left open by a crash or power loss get packed on startup.
        Corrupt/empty outbox archives are dropped so they can't block uploads."""
        for p in self.outbox.glob("*.part"):
            p.unlink(missing_ok=True)
        for p in self.outbox.glob("*.tar.gz.part"):
            p.unlink(missing_ok=True)
        for p in list(self.outbox_files()):
            if not self._archive_ok(p):
                self.log.warning("dropping corrupt outbox file %s (%d bytes)", p.name, _size(p))
                p.unlink(missing_ok=True)
                self.pruned += 1
        for f in sorted(self.active_dir.glob("*.jsonl")):
            self._pack(f.stem)

    @staticmethod
    def _archive_ok(path: Path) -> bool:
        """True if path is a non-empty .tar.gz with at least one member."""
        if _size(path) < 24:
            return False
        try:
            with tarfile.open(path, "r:gz") as tar:
                return any(tar)  # memberless gzip reads as "empty file"
        except (OSError, tarfile.TarError):
            return False

    def _ticker(self):
        last_health = last_disk = 0.0
        while True:
            time.sleep(1.0)
            now = time.monotonic()
            if now - last_disk >= DISK_CHECK_S:
                last_disk = now
                self._check_disk()
            if now - last_health >= HEALTH_EVERY_S:
                last_health = now
                data = {}
                if self.health_fn:
                    try:
                        data = dict(self.health_fn() or {})
                    except Exception as e:
                        data = {"error": f"{type(e).__name__}: {e}"[:200]}
                data.update(disk_free_mb=self.disk_free_mb, dropped=self.dropped,
                            outbox_files=len(self.outbox_files()))
                self.put(("event", time.time(), "health", data))
            self.put(("tick",))

    def _check_disk(self):
        try:
            free = shutil.disk_usage(self.root).free
        except OSError:
            return
        self.disk_free_mb = round(free / (1 << 20))
        was = self.paused
        self.paused = free < self.min_free
        if self.paused and not was:
            self.log.warning("free disk below %d MB: logging paused", self.min_free >> 20)
        elif was and not self.paused:
            self.log.warning("free disk recovered: logging resumed")

    def _writer(self):
        while True:
            item = self.q.get()
            try:
                kind = item[0]
                if kind == "event":
                    self._write_event(*item[1:])
                elif kind == "snap":
                    self._write_snap(*item[1:])
                elif kind == "run_start":
                    self._open("run", run_id=item[1], meta=item[2])
                elif kind == "run_end":
                    self._write_event(time.time(), "run_end", item[1])
                    self._open("idle")
                elif kind == "tick":
                    if (self._seg_file is not None and self.run_id is None
                            and time.monotonic() - self._seg_t > IDLE_ROTATE_S):
                        self._open("idle")
            except Exception:
                self.log.exception("log writer error")

    def _open(self, label: str, run_id: Optional[str] = None, meta: Optional[dict] = None):
        self._close()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}_{label}"
        n = 1
        while (self.active_dir / f"{name}.jsonl").exists() or (self.outbox / f"{name}.tar.gz").exists():
            n += 1
            name = f"{stamp}_{label}{n}"
        self.run_id = run_id
        self._seg_name = name
        self._seg_t = time.monotonic()
        self._seg_bytes = 0
        try:
            self._seg_file = open(self.active_dir / f"{name}.jsonl", "a", buffering=1)
        except OSError:
            self._seg_file = None
            self.log.warning("cannot open log segment %s", name)
            return
        header = {"segment": name, "label": label, "run_id": run_id}
        header.update(meta or {})
        self._write_event(time.time(), "segment_start", header)

    def _close(self):
        f, name = self._seg_file, self._seg_name
        self._seg_file = None
        self._seg_name = None
        self.run_id = None
        if f is None or name is None:
            return
        try:
            f.close()
        except OSError:
            pass
        self._pack(name)

    def _write_event(self, t: float, etype: str, data: dict):
        if self.paused:
            self.dropped += 1
            return
        if self._seg_file is None:
            self._open("idle")
            if self._seg_file is None:
                self.dropped += 1
                return
        rec = {"t": round(t, 3), "type": etype}
        rec.update(data)
        line = json.dumps(rec, default=str, separators=(",", ":")) + "\n"
        try:
            self._seg_file.write(line)
        except (OSError, ValueError):
            self.dropped += 1
            return
        self.events += 1
        self._seg_bytes += len(line)
        if self._seg_bytes > MAX_SEGMENT_BYTES:
            label = "run" if self.run_id else "idle"
            run_id = self.run_id
            self._open(label, run_id=run_id, meta={"continued": True})

    def _write_snap(self, t: float, frame, reason: str, annotate: Optional[Callable]):
        if self.paused or cv2 is None:
            return
        if self._seg_file is None:
            self._open("idle")
        if self._seg_name is None:
            return
        try:
            if annotate is not None:
                frame = annotate(frame)
            ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), SNAP_QUALITY])
            if not ok:
                return
            d = self.active_dir / f"{self._seg_name}_snaps"
            d.mkdir(exist_ok=True)
            fname = f"{time.strftime('%H%M%S', time.localtime(t))}_{int(t * 1000) % 1000:03d}_{reason}.jpg"
            (d / fname).write_bytes(jpg.tobytes())
        except Exception:
            self.log.exception("snapshot failed")
            return
        self.snapshots += 1
        self._write_event(t, "snapshot", {"file": f"snaps/{fname}", "reason": reason})

    def _pack(self, name: str):
        """active/<name>.jsonl (+ _snaps/) -> outbox/<name>.tar.gz, then enforce the cap."""
        src = self.active_dir / f"{name}.jsonl"
        snaps = self.active_dir / f"{name}_snaps"
        dst = self.outbox / f"{name}.tar.gz"
        part = dst.with_name(dst.name + ".part")  # foo.tar.gz.part (not foo.tar.part)
        try:
            if src.exists() and src.stat().st_size > 0:
                with tarfile.open(part, "w:gz") as tar:
                    tar.add(src, arcname="events.jsonl")
                    if snaps.is_dir():
                        for p in sorted(snaps.iterdir()):
                            if p.is_file() and p.stat().st_size > 0:
                                tar.add(p, arcname=f"snaps/{p.name}")
                if not self._archive_ok(part):
                    self.log.warning("packing %s produced an empty archive — discarded", name)
                    part.unlink(missing_ok=True)
                else:
                    os.replace(part, dst)
            src.unlink(missing_ok=True)
            if snaps.is_dir():
                shutil.rmtree(snaps, ignore_errors=True)
        except (OSError, tarfile.TarError):
            self.log.exception("packing %s failed", name)
            part.unlink(missing_ok=True)
            return
        self._enforce_cap()

    def _enforce_cap(self):
        files = self.outbox_files()
        total = sum(_size(f) for f in files)
        while files and total > self.outbox_cap:
            f = files.pop(0)
            total -= _size(f)
            f.unlink(missing_ok=True)
            self.pruned += 1
            self.log.warning("outbox over %d MB: deleted unsent %s", self.outbox_cap >> 20, f.name)


class Uploader:
    """Sends outbox files to the Local server (POST /logs/upload) when idle."""

    def __init__(self, elog: EventLog, remote, busy_fn: Callable[[], bool], every_s: float = 5.0):
        self.elog = elog
        self.remote = remote
        self.busy_fn = busy_fn
        self.every_s = every_s
        self.sent = 0
        self.last_upload: Optional[float] = None
        self.last_error: Optional[str] = None
        self.log = logging.getLogger("ugv.log.upload")

    def start(self):
        threading.Thread(target=self._loop, name="ugv-log-upload", daemon=True).start()

    def _loop(self):
        while True:
            time.sleep(self.every_s)
            try:
                while self._ready():
                    files = self.elog.outbox_files()
                    if not files:
                        break
                    if not self._send(files[0]):
                        break
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"[:200]

    def _ready(self) -> bool:
        return bool(self.remote.available and self.remote.url and not self.busy_fn())

    def _drop(self, path: Path, why: str):
        """Remove a bad outbox file so it can't block the rest of the queue."""
        self.log.warning("dropping %s: %s", path.name, why)
        path.unlink(missing_ok=True)
        self.elog.pruned += 1
        self.last_error = why

    def _send(self, path: Path) -> bool:
        if not self.elog._archive_ok(path):
            self._drop(path, f"corrupt or empty ({_size(path)} bytes)")
            return True   # keep going through the outbox
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        u = urlparse(self.remote.url)
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        conn = cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=30)
        try:
            conn.request("POST", f"/logs/upload?name={quote(path.name)}", body=data,
                         headers={"Content-Type": "application/gzip",
                                  "Content-Length": str(len(data)),
                                  "X-SHA256": digest})
            r = conn.getresponse()
            body = r.read()
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"[:200]
            return False
        finally:
            conn.close()
        try:
            msg = json.loads(body)
        except ValueError:
            msg = {}
        if r.status != 200 or not msg.get("ok") or msg.get("sha256") != digest:
            err = msg.get("error") or f"HTTP {r.status}"
            # Permanent: bad archive / name. Transient: network, checksum (retry).
            if "unpack failed" in err or "empty" in err or "bad name" in err:
                self._drop(path, err)
                return True
            self.last_error = err
            self.log.warning("upload of %s failed: %s", path.name, err)
            return False
        path.unlink(missing_ok=True)
        self.sent += 1
        self.last_upload = time.time()
        self.last_error = None
        return True

    def status(self) -> dict[str, Any]:
        return {
            "sent": self.sent,
            "last_upload": self.last_upload,
            "error": self.last_error,
        }


# ---- module-level API ------------------------------------------------------
_log: Optional[EventLog] = None
_uploader: Optional[Uploader] = None


def setup(root: Path = ROOT / "logs", verbose: bool = False, health_fn=None,
          outbox_cap_mb: float = 300, min_free_mb: float = 1000) -> EventLog:
    """Console + rotating text log + structured event log. Call once at startup."""
    global _log
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(fmt)
    text = logging.handlers.RotatingFileHandler(root / "ugv.log", maxBytes=1 << 20, backupCount=3)
    text.setLevel(logging.INFO)
    text.setFormatter(fmt)
    events = _EventHandler(level=logging.WARNING)
    base = logging.getLogger()
    base.setLevel(logging.DEBUG)
    for h in (console, text, events):
        base.addHandler(h)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)  # one line per request is noise
    _log = EventLog(root, outbox_cap_mb=outbox_cap_mb, min_free_mb=min_free_mb, health_fn=health_fn)
    _log.start()
    return _log


def start_uploader(remote, busy_fn: Callable[[], bool]):
    global _uploader
    if _log is not None and _uploader is None:
        _uploader = Uploader(_log, remote, busy_fn)
        _uploader.start()


def event(etype: str, **data):
    if _log is not None:
        _log.put(("event", time.time(), etype, data))


def run_start(**meta) -> Optional[str]:
    """New segment for an Auto run; returns its run id."""
    if _log is None:
        return None
    run_id = time.strftime("%Y%m%d-%H%M%S")
    _log.put(("run_start", run_id, meta))
    return run_id


def run_end(**data):
    if _log is not None:
        _log.put(("run_end", data))


def snapshot(frame, reason: str, annotate: Optional[Callable] = None, force: bool = False):
    """Queue a small JPEG (at most one per second unless forced). `frame` should
    already be small; `annotate(frame) -> frame` runs on the writer thread."""
    if _log is None or frame is None or cv2 is None:
        return
    if not force and not _log.snapshot_due():
        return
    h, w = frame.shape[:2]
    if w > SNAP_WIDTH:
        frame = cv2.resize(frame, (SNAP_WIDTH, int(h * SNAP_WIDTH / w)), interpolation=cv2.INTER_AREA)
    else:
        frame = frame.copy()
    reason = re.sub(r"[^\w-]+", "_", reason)[:24] or "snap"
    _log.put(("snap", time.time(), frame, reason, annotate))


def status() -> dict[str, Any]:
    if _log is None:
        return {"enabled": False}
    st = {"enabled": True, **_log.status()}
    st["upload"] = _uploader.status() if _uploader else None
    return st

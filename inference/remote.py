"""Client for remote AI tiers (Local = nearby computer now, Cloud later).

The server announces itself (POST /api/local/hello on the Pi) or is given a fixed
URL. Frames go out one at a time as JPEG; depth comes back as a small float16
disparity image that the Pi post-processes exactly like its own model's output.
A tier counts as down after `fail_limit` failures in a row and only comes back
after `recover_ok` good health checks in a row, so a flaky link can't flip-flop.
"""
from __future__ import annotations

import base64
import http.client
import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse

import numpy as np

import ugv_log

log = ugv_log.get("ugv.remote")

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass
class RemoteResult:
    disparity: np.ndarray
    model: str
    infer_ms: float   # model time on the server
    rtt_ms: float     # whole round trip seen by the Pi (encode + network + server)


def _ema(old: Optional[float], new: float, a: float = 0.3) -> float:
    return new if old is None else old + a * (new - old)


class RemoteTier:
    def __init__(
        self,
        name: str = "local",
        timeout: float = 0.5,
        fail_limit: int = 3,
        recover_ok: int = 3,
        stale_sec: float = 6.0,
        jpeg_width: int = 512,
        jpeg_quality: int = 80,
    ):
        self.name = name
        self.timeout = timeout
        self.fail_limit = fail_limit
        self.recover_ok = recover_ok
        self.stale_sec = stale_sec
        self.jpeg_width = jpeg_width
        self.jpeg_quality = jpeg_quality
        self.url: Optional[str] = None
        self.static = False
        self.info: dict[str, Any] = {}
        self.last_hello = 0.0
        self.rtt_ms: Optional[float] = None       # EMA of real /infer round trips
        self.last_infer_t = 0.0
        self.net_ms: Optional[float] = None       # EMA of /health round trips (network only)
        self.server_infer_ms: Optional[float] = None
        self.failures = 0
        self.down = False
        self._ok_streak = 0
        self.last_error: Optional[str] = None
        self._lock = threading.Lock()
        self._conn: Optional[http.client.HTTPConnection] = None
        self._hconn: Optional[http.client.HTTPConnection] = None
        self._health_thread: Optional[threading.Thread] = None

    # ---- discovery -------------------------------------------------------
    def set_url(self, url: str):
        """Fixed server URL (e.g. --local-url, or a Cloud endpoint later)."""
        self._set(url.rstrip("/"))
        self.static = True
        self._ensure_health()

    def hello(self, host: str, port: int, info: Optional[dict] = None):
        """Called when the server announces itself."""
        if not self.static:
            self._set(f"http://{host}:{int(port)}")
        self.info = dict(info or {})
        self.last_hello = time.monotonic()
        self._ensure_health()

    def _set(self, url: str):
        if url != self.url:
            with self._lock:
                self._close()
                self.url = url
            self.failures, self.down, self._ok_streak = 0, False, 0
            self.rtt_ms = self.net_ms = None
            log.info("%s server at %s", self.name, url)
            ugv_log.event("remote", tier=self.name, state="registered", url=url)

    @property
    def registered(self) -> bool:
        if self.url is None:
            return False
        return self.static or (time.monotonic() - self.last_hello) < self.stale_sec

    @property
    def available(self) -> bool:
        return self.registered and not self.down

    def latency_ms(self) -> Optional[float]:
        """Expected round trip for one frame: measured if recent, else estimated from health pings."""
        if self.rtt_ms is not None and time.monotonic() - self.last_infer_t < 5.0:
            return self.rtt_ms
        if self.net_ms is not None and self.server_infer_ms is not None:
            return self.net_ms + self.server_infer_ms + 15.0  # + JPEG encode/upload
        return self.rtt_ms

    # ---- requests --------------------------------------------------------
    def _close(self):
        for attr in ("_conn", "_hconn"):
            conn = getattr(self, attr)
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def _request(self, method: str, path: str, body: Optional[bytes], headers: dict,
                 timeout: float, conn_attr: str = "_conn") -> tuple[int, bytes]:
        u = urlparse(self.url or "")
        conn = getattr(self, conn_attr, None)
        if conn is None:
            cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
            conn = cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=timeout)
            setattr(self, conn_attr, conn)
        conn.timeout = timeout
        if conn.sock is not None:
            conn.sock.settimeout(timeout)
        try:
            conn.request(method, path, body=body, headers=headers)
            r = conn.getresponse()
            return r.status, r.read()
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            setattr(self, conn_attr, None)
            raise

    def _fail(self, err: str):
        self.last_error = err
        self.failures += 1
        self._ok_streak = 0
        if self.failures >= self.fail_limit and not self.down:
            self.down = True
            log.warning("%s marked down after %d failures: %s", self.name, self.failures, err)
            ugv_log.event("remote", tier=self.name, state="down", error=err)

    def infer_depth(self, frame) -> Optional[RemoteResult]:
        """One frame → disparity. Returns None (and counts a failure) on any problem."""
        if not self.registered or cv2 is None or frame is None:
            return None
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        if w > self.jpeg_width:
            frame = cv2.resize(frame, (self.jpeg_width, int(h * self.jpeg_width / w)),
                               interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return None
        try:
            with self._lock:
                status, data = self._request("POST", "/infer/depth", jpg.tobytes(),
                                             {"Content-Type": "image/jpeg"}, self.timeout)
            if status != 200:
                raise RuntimeError(f"HTTP {status}")
            msg = json.loads(data)
            if not msg.get("ok"):
                raise RuntimeError(msg.get("error") or "server error")
            hh, ww = msg["shape"]
            disp = np.frombuffer(base64.b64decode(msg["disparity"]), dtype=np.float16)
            disp = disp.reshape(int(hh), int(ww)).astype(np.float32)
        except Exception as e:
            self._fail(f"{type(e).__name__}: {e}"[:120])
            return None
        rtt = (time.perf_counter() - t0) * 1000.0
        self.rtt_ms = _ema(self.rtt_ms, rtt)
        self.last_infer_t = time.monotonic()
        self.server_infer_ms = float(msg.get("infer_ms") or 0.0)
        if not self.down:
            self.failures = 0
        self.last_error = None
        return RemoteResult(disp, str(msg.get("model") or "remote"), self.server_infer_ms, rtt)

    # ---- health ----------------------------------------------------------
    def _ensure_health(self):
        if self._health_thread is None:
            self._health_thread = threading.Thread(target=self._health_loop, daemon=True)
            self._health_thread.start()

    def _health_loop(self):
        while True:
            time.sleep(1.0)
            if not self.registered:
                continue
            t0 = time.perf_counter()
            try:
                status, data = self._request("GET", "/health", None, {}, 1.0, conn_attr="_hconn")
                msg = json.loads(data)
                if status != 200 or not msg.get("ok"):
                    raise RuntimeError(msg.get("error") or f"HTTP {status}")
            except Exception as e:
                self._fail(f"health: {type(e).__name__}: {e}"[:120])
                continue
            self.net_ms = _ema(self.net_ms, (time.perf_counter() - t0) * 1000.0)
            if msg.get("infer_ms") is not None:
                self.server_infer_ms = float(msg["infer_ms"])
            self.info.update({k: msg.get(k) for k in ("name", "tasks", "version")})
            if self.down:
                self._ok_streak += 1
                if self._ok_streak >= self.recover_ok:
                    self.down, self.failures, self._ok_streak = False, 0, 0
                    self.last_error = None
                    log.info("%s recovered", self.name)
                    ugv_log.event("remote", tier=self.name, state="recovered")
            else:
                self.failures = 0

    def status(self) -> dict[str, Any]:
        lat = self.latency_ms()
        if self.url is None:
            state = "not connected"
        elif not self.registered:
            state = "lost (no announce)"
        elif self.down:
            state = "down"
        else:
            state = "connected"
        return {
            "name": self.name,
            "state": state,
            "available": self.available,
            "url": self.url,
            "host": self.info.get("name"),
            "model": (self.info.get("tasks") or {}).get("depth"),
            "latency_ms": None if lat is None else round(lat, 1),
            "net_ms": None if self.net_ms is None else round(self.net_ms, 1),
            "server_infer_ms": None if self.server_infer_ms is None else round(self.server_infer_ms, 1),
            "failures": self.failures,
            "error": self.last_error,
        }

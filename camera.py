"""USB camera capture + MJPEG frames for the dashboard Camera tab.

Target: Waveshare IMX335 5MP USB Camera (B) on /dev/video0 (UVC / V4L2).
"""
from __future__ import annotations

import threading
import time
from typing import Any, Generator, Optional

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


class Camera:
    def __init__(self, device: str = "/dev/video0", width: int = 640, height: int = 480, fps: int = 15):
        self.device = device
        self.width = width
        self.height = height
        self.fps = max(1, fps)
        self._cap = None
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._error: Optional[str] = None
        self._ok = False

    def status(self) -> dict[str, Any]:
        return {
            "ok": self._ok,
            "device": self.device,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "error": self._error,
            "running": self._running,
        }

    def start(self) -> bool:
        if cv2 is None:
            self._error = "opencv not installed (pip install opencv-python-headless)"
            self._ok = False
            return False
        with self._lock:
            if self._running:
                return self._ok
            self._error = None
            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.device)
            if not cap.isOpened():
                self._error = f"cannot open {self.device}"
                self._ok = False
                return False
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self.width)
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.height)
            self._cap = cap
            self._running = True
            self._ok = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            return True

    def stop(self):
        with self._lock:
            self._running = False
            cap = self._cap
            self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        self._ok = False

    def _loop(self):
        period = 1.0 / self.fps
        while self._running and self._cap is not None:
            t0 = time.monotonic()
            try:
                ok, frame = self._cap.read()
            except Exception as e:
                self._error = str(e)
                self._ok = False
                time.sleep(0.5)
                continue
            if not ok or frame is None:
                self._error = "camera read failed"
                self._ok = False
                time.sleep(0.2)
                continue
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok:
                with self._lock:
                    self._jpeg = buf.tobytes()
                self._ok = True
                self._error = None
            dt = time.monotonic() - t0
            if dt < period:
                time.sleep(period - dt)

    def get_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg

    def mjpeg_stream(self) -> Generator[bytes, None, None]:
        if not self.start():
            return
        boundary = b"--frame"
        while self._running:
            frame = self.get_jpeg()
            if frame is None:
                time.sleep(0.05)
                continue
            yield (
                boundary
                + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(frame)).encode()
                + b"\r\n\r\n"
                + frame
                + b"\r\n"
            )
            time.sleep(1.0 / self.fps)

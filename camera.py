"""USB camera capture + shared BGR/JPEG frames for dashboard + Edge Auto.

Target: Waveshare IMX335 5MP USB Camera (B) on /dev/video0 (UVC / V4L2).
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Generator, Optional

log = logging.getLogger("ugv.camera")

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

Annotator = Callable[[Any], Any]


class Camera:
    def __init__(self, device: str = "/dev/video0", width: int = 640, height: int = 480, fps: int = 15):
        self.device = device
        self.width = width
        self.height = height
        self.fps = max(1, fps)
        self._cap = None
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._frame = None  # latest BGR ndarray
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._err: Optional[str] = None
        self._ok = False
        self._annotator: Optional[Annotator] = None

    @property
    def _error(self) -> Optional[str]:
        return self._err

    @_error.setter
    def _error(self, msg: Optional[str]):
        """Set every frame, so only changes are logged."""
        prev, self._err = self._err, msg
        if msg and msg != prev:
            log.warning("camera %s: %s", self.device, msg)
        elif prev and not msg:
            log.info("camera %s ok again", self.device)

    def set_annotator(self, fn: Optional[Annotator]):
        """Optional BGR→BGR hook used by the MJPEG stream (e.g. draw YOLO boxes)."""
        self._annotator = fn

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
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always hand nav the newest frame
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
            with self._lock:
                self._frame = frame
            self._ok = True
            self._error = None
            dt = time.monotonic() - t0
            if dt < period:
                time.sleep(period - dt)

    def get_frame(self):
        """Copy of latest BGR frame, or None."""
        with self._lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def get_jpeg(self, annotated: bool = False) -> Optional[bytes]:
        frame = self.get_frame()
        if frame is None or cv2 is None:
            return None
        if annotated and self._annotator is not None:
            try:
                frame = self._annotator(frame)
            except Exception:
                pass
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        return buf.tobytes() if ok else None

    def mjpeg_stream(self, annotated: bool = False) -> Generator[bytes, None, None]:
        if not self.start():
            return
        boundary = b"--frame"
        while self._running:
            jpeg = self.get_jpeg(annotated=annotated)
            if jpeg is None:
                time.sleep(0.05)
                continue
            yield (
                boundary
                + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(jpeg)).encode()
                + b"\r\n\r\n"
                + jpeg
                + b"\r\n"
            )
            time.sleep(1.0 / self.fps)

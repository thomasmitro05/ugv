"""Edge Auto loop: camera → YOLO → obstacle nav → UART speeds."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

from inference.edge_yolo import EdgeYOLO, draw_detections
from nav.obstacle import ObstacleNavigator, NavCommand


class Autonomy:
    def __init__(
        self,
        camera,
        send_cmd: Callable[[dict], None],
        is_estopped: Callable[[], bool],
        set_deadline: Callable[[float], None],
        speed_cmd: Callable[[float, float], dict],
        stop_cmd: dict,
        cruise_speed: float = 0.12,
        max_speed: float = 0.3,
        model_name: str = "models/yolo11n.onnx",
        infer_hz: float = 2.5,
    ):
        self.camera = camera
        self._send = send_cmd
        self._is_estopped = is_estopped
        self._set_deadline = set_deadline
        self._speed_cmd = speed_cmd
        self._stop_cmd = stop_cmd
        self.yolo = EdgeYOLO(model_name=model_name)
        self.nav = ObstacleNavigator(cruise_speed=cruise_speed, max_speed=max_speed)
        self.infer_period = 1.0 / max(0.5, infer_hz)
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._last_cmd = NavCommand(0.0, 0.0, "idle")
        self._error: Optional[str] = None
        self.tier = "edge"
        self.max_speed = max_speed

    def set_cruise_speed(self, speed: float):
        """Dashboard speed becomes Auto cruise default; nav may still slow/turn/stop."""
        self.nav.set_speeds(speed, max_speed=self.max_speed)

    def status(self) -> dict[str, Any]:
        with self._lock:
            cmd = self._last_cmd
            dets = [d.to_dict() for d in self.yolo.last_detections]
            return {
                "running": self._running,
                "tier": self.tier,
                "model": self.yolo.model_name,
                "model_ready": self.yolo.ready,
                "inference_ms": self.yolo.last_inference_ms,
                "reason": cmd.reason,
                "left": cmd.left,
                "right": cmd.right,
                "cruise_speed": self.nav.cruise_speed,
                "max_speed": self.max_speed,
                "detections": dets,
                "detection_count": len(dets),
                "error": self._error or self.yolo.error,
            }

    def annotate(self, frame):
        with self._lock:
            dets = list(self.yolo.last_detections)
            reason = self._last_cmd.reason if self._running else ""
        return draw_detections(frame, dets, reason=reason)

    def start(self, cruise_speed: Optional[float] = None) -> tuple[bool, str]:
        if self._is_estopped():
            return False, "E-STOP active — re-arm first"
        if cruise_speed is not None:
            self.set_cruise_speed(cruise_speed)
        if not self.camera.start():
            err = self.camera.status().get("error") or "camera unavailable"
            return False, err
        if not self.yolo.load():
            return False, self.yolo.error or "YOLO failed to load"
        with self._lock:
            if self._running:
                return True, "already running"
            self._running = True
            self._error = None
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return True, "auto started (edge)"

    def stop(self, send_stop: bool = True):
        with self._lock:
            self._running = False
        if send_stop:
            try:
                self._send(self._stop_cmd)
            except Exception:
                pass
            self._set_deadline(0.0)

    def _loop(self):
        last_infer = 0.0
        last_send = 0.0
        cmd = NavCommand(0.0, 0.0, "starting")
        while True:
            with self._lock:
                if not self._running:
                    break
            if self._is_estopped():
                self._error = "stopped by E-STOP"
                self.stop(send_stop=True)
                break

            now = time.monotonic()
            if now - last_infer >= self.infer_period:
                frame = self.camera.get_frame()
                if frame is None:
                    self._error = "waiting for camera frame"
                    time.sleep(0.05)
                    continue
                h, w = frame.shape[:2]
                dets = self.yolo.predict(frame)
                cmd = self.nav.compute(dets, w, h)
                with self._lock:
                    self._last_cmd = cmd
                last_infer = now
                self._error = None

            if now - last_send >= 0.15:
                try:
                    self._send(self._speed_cmd(cmd.left, cmd.right))
                    self._set_deadline(time.monotonic() + 0.45)
                    last_send = now
                except Exception as e:
                    self._error = str(e)
                    self.stop(send_stop=False)
                    break

            time.sleep(0.02)

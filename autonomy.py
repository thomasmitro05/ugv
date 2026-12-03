"""Edge Auto loop: camera → depth → obstacle nav → UART speeds.

YOLO stays available on the EdgeYOLO instance for future semantic tasks
(follow / find) but is not loaded or run during reactive Auto.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Optional

from inference.edge_depth import EdgeDepth, draw_depth_overlay
from inference.edge_yolo import EdgeYOLO, draw_detections
from nav.heading import HeadingTracker, analyze_spin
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
        yolo_model: str = "models/yolo11n.onnx",
        depth_model: str = "models/depth_anything_v2_small.onnx",
        infer_hz: float = 2.5,
        request_imu: Optional[Callable[[], None]] = None,
    ):
        self.camera = camera
        self._request_imu = request_imu
        self.heading = HeadingTracker()
        self._imu_log = None   # /tmp/ugv-imu.log while Auto runs
        self._imu_logged_keys = False
        self._send = send_cmd
        self._is_estopped = is_estopped
        self._set_deadline = set_deadline
        self._speed_cmd = speed_cmd
        self._stop_cmd = stop_cmd
        # Kept for future follow/find; unused by Auto nav today
        self.yolo = EdgeYOLO(model_name=yolo_model)
        self.depth = EdgeDepth(model_name=depth_model)
        self.nav = ObstacleNavigator(cruise_speed=cruise_speed, max_speed=max_speed)
        self.infer_period = 1.0 / max(0.5, infer_hz)
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._last_cmd = NavCommand(0.0, 0.0, "idle")
        self._cmd_time = 0.0
        self._error: Optional[str] = None
        self.tier = "edge"
        self.max_speed = max_speed

    def set_cruise_speed(self, speed: float):
        """Dashboard speed becomes Auto cruise default; nav may still slow/turn/backup."""
        self.nav.set_speeds(speed, max_speed=self.max_speed)

    def on_feedback(self, msg: dict):
        """Chassis serial feedback; IMU replies (T:1002) carry yaw in "y"."""
        if msg.get("T") != 1002 or "y" not in msg:
            return
        try:
            y = float(msg["y"])
        except (TypeError, ValueError):
            return
        self.heading.on_yaw(y)
        log = self._imu_log
        if log is not None:
            try:
                if not self._imu_logged_keys:
                    log.write(f"# first IMU message: {msg}\n")
                    self._imu_logged_keys = True
                h, g = self.heading.heading, self.heading.goal
                err = self.heading.error_right()
                cmd = self._last_cmd
                log.write(
                    f"{time.monotonic():.2f} raw_y={y} "
                    f"hdg={'-' if h is None else f'{math.degrees(h):.1f}'} "
                    f"goal={'-' if g is None else f'{math.degrees(g):.1f}'} "
                    f"err={'-' if err is None else f'{math.degrees(err):.1f}'} "
                    f"L={cmd.left:.2f} R={cmd.right:.2f} rej={self.heading.rejected} | {cmd.reason}\n"
                )
            except (OSError, ValueError):
                pass

    def calibrate_heading(self, speed: float = 0.1, spin_sec: float = 1.2) -> tuple[bool, str]:
        """Pivot right in place briefly and learn the IMU yaw sign/units."""
        with self._lock:
            if self._running:
                return False, "stop Auto before calibrating"
        if self._request_imu is None:
            return False, "no serial connection to the robot"
        if self._is_estopped():
            return False, "E-STOP active — re-arm first"

        def read_yaw(after: float) -> Optional[float]:
            self._request_imu()
            deadline = time.monotonic() + 0.3
            while time.monotonic() < deadline:
                if self.heading.yaw_t > after:
                    return self.heading.yaw
                time.sleep(0.01)
            return None

        start = time.monotonic()
        first = read_yaw(start)
        if first is None:
            return False, "no IMU reply from the robot ({\"T\":126})"
        samples = [first]
        try:
            end = time.monotonic() + spin_sec
            while time.monotonic() < end:
                if self._is_estopped():
                    return False, "stopped by E-STOP"
                self._send(self._speed_cmd(speed, -speed))
                self._set_deadline(time.monotonic() + 0.45)
                t = time.monotonic()
                y = read_yaw(t)
                if y is not None:
                    samples.append(y)
                time.sleep(max(0.0, 0.2 - (time.monotonic() - t)))
        finally:
            try:
                self._send(self._stop_cmd)
            except Exception:
                pass
            self._set_deadline(0.0)
        time.sleep(0.4)  # let it coast to a stop
        y = read_yaw(time.monotonic())
        if y is not None:
            samples.append(y)
        cal, msg = analyze_spin(samples)
        if cal is None:
            return False, msg
        self.heading.save(cal)
        return True, msg

    def status(self) -> dict[str, Any]:
        with self._lock:
            cmd = self._last_cmd
            depth = self.depth.last_info.to_dict() if self.depth.last_info else None
            depth_ms = self.depth.last_inference_ms
            return {
                "running": self._running,
                "tier": self.tier,
                "nav": "depth",
                "model": self.yolo.model_name,
                "depth_model": self.depth.model_name,
                "model_ready": self.depth.ready,
                "yolo_ready": self.yolo.ready,
                "depth_ready": self.depth.ready,
                "inference_ms": depth_ms,
                "yolo_ms": None,
                "depth_ms": depth_ms,
                "reason": cmd.reason,
                "left": cmd.left,
                "right": cmd.right,
                "cruise_speed": self.nav.cruise_speed,
                "max_speed": self.max_speed,
                "detections": [],
                "detection_count": 0,
                "depth": depth,
                "floor_calibrated": self.depth.floor_calibrated,
                "heading": self.heading.status(),
                "heading_calibrated": self.heading.calibrated,
                "error": self._error or self.depth.error,
            }

    def calibrate_floor(self, samples: int = 5) -> tuple[bool, str]:
        """Record the empty-floor depth profile. Robot must face clear floor."""
        with self._lock:
            if self._running:
                return False, "stop Auto before calibrating"
        if not self.camera.start():
            return False, self.camera.status().get("error") or "camera unavailable"
        if not self.depth.load():
            return False, self.depth.error or "depth model failed to load"
        frames = []
        deadline = time.monotonic() + 5.0
        while len(frames) < samples and time.monotonic() < deadline:
            f = self.camera.get_frame()
            if f is not None:
                frames.append(f)
            time.sleep(0.2)
        return self.depth.calibrate_floor(frames)

    def annotate(self, frame):
        with self._lock:
            depth_map = None if self.depth.last_depth is None else self.depth.last_depth.copy()
            reason = self._last_cmd.reason if self._running else ""
            info = self.depth.last_info
            clearance = info.clearance if info else None
            heading = self._last_cmd.heading if self._running else None
        out = draw_depth_overlay(frame, depth_map, clearance, heading)
        return draw_detections(out, [], reason=reason)

    def start(self, cruise_speed: Optional[float] = None) -> tuple[bool, str]:
        if self._is_estopped():
            return False, "E-STOP active — re-arm first"
        if cruise_speed is not None:
            self.set_cruise_speed(cruise_speed)
        if not self.camera.start():
            err = self.camera.status().get("error") or "camera unavailable"
            return False, err
        if not self.depth.load():
            return False, self.depth.error or "depth model failed to load"
        with self._lock:
            if self._running:
                return True, "already running"
            self.nav.reset()
            self.heading.start()
            try:
                self._imu_log = open("/tmp/ugv-imu.log", "w", buffering=1)
                self._imu_logged_keys = False
            except OSError:
                self._imu_log = None
            self._running = True
            self._error = None
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return True, "auto started (edge depth)"

    def stop(self, send_stop: bool = True):
        with self._lock:
            self._running = False
        self.nav.reset()
        self.heading.stop()
        log, self._imu_log = self._imu_log, None
        if log is not None:
            try:
                log.close()
            except OSError:
                pass
        if send_stop:
            try:
                self._send(self._stop_cmd)
            except Exception:
                pass
            self._set_deadline(0.0)

    def _perceive(self):
        """Depth + nav on its own thread: inference (~0.4 s on the Pi) must not
        delay the heartbeat, or the 0.45 s watchdog stops the motors mid-run."""
        while True:
            with self._lock:
                if not self._running:
                    break
            t0 = time.monotonic()
            frame = self.camera.get_frame()
            if frame is None:
                self._error = "waiting for camera frame"
                time.sleep(0.05)
                continue
            h, w = frame.shape[:2]
            depth_info = self.depth.predict(frame)
            cmd = self.nav.compute(w, h, depth=depth_info,
                                   goal_err=self.heading.error_right())
            with self._lock:
                self._last_cmd = cmd
                self._cmd_time = time.monotonic()
            self._error = None
            time.sleep(max(0.0, self.infer_period - (time.monotonic() - t0)))

    def _loop(self):
        last_send = 0.0
        last_imu = 0.0
        with self._lock:
            self._last_cmd = NavCommand(0.0, 0.0, "starting")
            self._cmd_time = time.monotonic()
        threading.Thread(target=self._perceive, daemon=True).start()
        while True:
            with self._lock:
                if not self._running:
                    break
                cmd, cmd_age = self._last_cmd, time.monotonic() - self._cmd_time
            if self._is_estopped():
                self._error = "stopped by E-STOP"
                self.stop(send_stop=True)
                break

            now = time.monotonic()
            if cmd_age > 1.5:
                cmd = NavCommand(0.0, 0.0, "waiting for depth")

            if self._request_imu and now - last_imu >= 0.2:
                try:
                    self._request_imu()
                except Exception:
                    pass
                last_imu = now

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

"""Auto loop: camera → depth (Edge or Local, chosen by the scheduler) → obstacle nav → UART speeds.

YOLO stays available on the EdgeYOLO instance for future semantic tasks
(follow / find) but is not loaded or run during reactive Auto.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Optional

import ugv_log
from inference.edge_depth import EdgeDepth, draw_depth_overlay
from inference.edge_yolo import EdgeYOLO, draw_detections
from inference.remote import RemoteTier
from nav.heading import HeadingTracker, analyze_spin
from nav.obstacle import ObstacleNavigator, NavCommand
from scheduler import Scheduler

log = ugv_log.get("ugv.auto")


def _deg(rad: Optional[float]) -> Optional[float]:
    return None if rad is None else round(math.degrees(rad), 1)


def _cmd_class(cmd: NavCommand) -> str:
    """Coarse manoeuvre type; a change into anything but "drive" takes a snapshot."""
    if abs(cmd.left) < 1e-3 and abs(cmd.right) < 1e-3:
        return "stop"
    if cmd.left < 0 and cmd.right < 0:
        return "backup"
    if cmd.left * cmd.right < 0:
        return "pivot"
    if cmd.heading is not None and abs(cmd.heading) >= 0.6:
        return "hard_turn"
    return "drive"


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
        local_hz: float = 8.0,
        request_imu: Optional[Callable[[], None]] = None,
        local: Optional[RemoteTier] = None,
        context_fn: Optional[Callable[[], dict]] = None,
    ):
        self.camera = camera
        self._request_imu = request_imu
        self.heading = HeadingTracker()
        self._run_t0 = 0.0
        self._frames = 0
        self._cmd_cls = "drive"
        self._send = send_cmd
        self._is_estopped = is_estopped
        self._set_deadline = set_deadline
        self._speed_cmd = speed_cmd
        self._stop_cmd = stop_cmd
        # Kept for future follow/find; unused by Auto nav today
        self.yolo = EdgeYOLO(model_name=yolo_model)
        self.depth = EdgeDepth(model_name=depth_model)
        self.nav = ObstacleNavigator(cruise_speed=cruise_speed, max_speed=max_speed)
        self.local = local or RemoteTier("local")
        self.scheduler = Scheduler(self.local, context_fn)
        self.infer_period = 1.0 / max(0.5, infer_hz)
        self.local_period = 1.0 / max(0.5, local_hz)
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._last_cmd = NavCommand(0.0, 0.0, "idle")
        self._cmd_time = 0.0
        self._error: Optional[str] = None
        self.tier = "edge"          # tier that produced the latest depth frame
        self.cycle_ms: Optional[float] = None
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
        if self._running:
            ugv_log.event("imu", raw_y=y, hdg=_deg(self.heading.heading), goal=_deg(self.heading.goal),
                          err=_deg(self.heading.error_right()), rej=self.heading.rejected)

    @property
    def running(self) -> bool:
        return self._running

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

    def set_strategy(self, strategy: str) -> bool:
        return self.scheduler.set_strategy(strategy)

    def status(self) -> dict[str, Any]:
        with self._lock:
            cmd = self._last_cmd
            depth = self.depth.last_info.to_dict() if self.depth.last_info else None
            depth_ms = self.depth.last_inference_ms
            local = self.local.status()
            active_model = self.depth.last_model_id or self.depth.model_id
            local_model = local.get("model")
            return {
                "running": self._running,
                "tier": self.tier,
                "strategy": self.scheduler.strategy,
                "scheduler": self.scheduler.status(),
                "local": local,
                "nav": "depth",
                "model": self.yolo.model_name,
                "depth_model": active_model,
                "model_ready": self.depth.ready,
                "yolo_ready": self.yolo.ready,
                "depth_ready": self.depth.ready,
                "inference_ms": depth_ms,
                "cycle_ms": None if self.cycle_ms is None else round(self.cycle_ms, 1),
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
                "floor_calibrated": self.depth.floor_calibrated_for(active_model),
                "floor_calibrated_edge": self.depth.floor_calibrated,
                "floor_calibrated_local": (self.depth.floor_calibrated_for(local_model)
                                           if local_model else None),
                "heading": self.heading.status(),
                "heading_calibrated": self.heading.calibrated,
                "error": self._error or self.depth.error,
            }

    def calibrate_floor(self, samples: int = 5) -> tuple[bool, str]:
        """Record the empty-floor depth profile for the Pi model, and for the Local
        model too if it's connected. Robot must face clear floor."""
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
        ok, msg = self.depth.calibrate_floor(frames)
        if not ok:
            return ok, msg
        msg = f"Edge: {msg}"
        if self.local.available:
            results = [self.local.infer_depth(f) for f in frames]
            disps = [r.disparity for r in results if r is not None]
            model = next((r.model for r in results if r is not None), None)
            if model:
                lok, lmsg = self.depth.save_floor(model, disps)
                msg += f"; Local: {lmsg}"
            else:
                msg += f"; Local failed ({self.local.last_error})"
        else:
            msg += "; Local not connected (calibrate again once it is)"
        return True, msg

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
        if self.scheduler.edge_ms is None:
            # The scheduler compares tiers, so measure the Pi once up front
            f = self.camera.get_frame()
            if f is not None:
                t = time.perf_counter()
                if self.depth.predict(f) is not None:
                    self.scheduler.report_edge((time.perf_counter() - t) * 1000.0)
        with self._lock:
            if self._running:
                return True, "already running"
            self.nav.reset()
            self.heading.start()
            local = self.local.status()
            ugv_log.run_start(
                strategy=self.scheduler.strategy, cruise_speed=self.nav.cruise_speed,
                max_speed=self.max_speed, edge_model=self.depth.model_id,
                local_model=local.get("model"), local_state=local["state"],
                edge_ms=self.scheduler.edge_ms, local_ms=local.get("latency_ms"),
                floor_calibrated_edge=self.depth.floor_calibrated,
                heading_calibrated=self.heading.calibrated, goal=_deg(self.heading.goal),
                scheduler_config=self.scheduler.status()["config"],
                nav={k: v for k, v in vars(self.nav).items()
                     if not k.startswith("_") and isinstance(v, (int, float))},
            )
            self._run_t0 = time.monotonic()
            self._frames = 0
            self._cmd_cls = "drive"
            self._running = True
            self._error = None
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        log.info("Auto started (%s, %.2f m/s)", self.scheduler.strategy, self.nav.cruise_speed)
        frame = self.camera.get_frame()
        ugv_log.snapshot(frame, "start", force=True)
        return True, f"auto started ({self.scheduler.strategy})"

    def stop(self, send_stop: bool = True, reason: str = "stopped"):
        with self._lock:
            was_running, self._running = self._running, False
        self.nav.reset()
        self.heading.stop()
        if was_running:
            dur = time.monotonic() - self._run_t0
            log.info("Auto stopped (%s) after %.1f s", reason, dur)
            ugv_log.run_end(reason=reason, duration_s=round(dur, 1), frames=self._frames,
                            error=self._error)
        if send_stop:
            try:
                self._send(self._stop_cmd)
            except Exception:
                pass
            self._set_deadline(0.0)

    def _depth(self, frame):
        """Depth for one frame on the tier the scheduler picks; Edge covers a Local failure."""
        h, w = frame.shape[:2]
        d = self.scheduler.decide(speed=self.nav.cruise_speed)
        if d.tier == "local":
            res = self.local.infer_depth(frame)
            if res is not None:
                self.tier = "local"
                return self.depth.process(res.disparity, w, h, res.model, res.rtt_ms)
            if self.scheduler.strategy == "local":
                self.tier = "local"
                return None   # Local only: stop rather than switch models mid-experiment
            self.scheduler.fallback(d, self.local.last_error)
        t = time.perf_counter()
        info = self.depth.predict(frame)
        if info is not None:
            self.scheduler.report_edge((time.perf_counter() - t) * 1000.0)
        self.tier = "edge"
        return info

    def _perceive(self):
        """Depth + nav on its own thread: inference (~0.4 s on the Pi) must not
        delay the heartbeat, or the 0.45 s watchdog stops the motors mid-run.
        If it crashes, commands go stale and the drive loop stops the robot."""
        try:
            self._perceive_loop()
        except Exception as e:
            self._error = f"perception crashed: {type(e).__name__}: {e}"
            log.exception("perception crashed")

    def _perceive_loop(self):
        while True:
            with self._lock:
                if not self._running:
                    break
            t0 = time.monotonic()
            frame = self.camera.get_frame()
            if frame is None:
                if self._error != "waiting for camera frame":
                    log.warning("Auto: waiting for camera frame")
                self._error = "waiting for camera frame"
                time.sleep(0.05)
                continue
            h, w = frame.shape[:2]
            goal_err = self.heading.error_right()
            depth_info = self._depth(frame)
            if depth_info is None and self.tier == "local":
                cmd = NavCommand(0.0, 0.0, f"Local unavailable — stopped ({self.local.last_error or 'no server'})")
            else:
                cmd = self.nav.compute(w, h, depth=depth_info, goal_err=goal_err)
            with self._lock:
                self._last_cmd = cmd
                self._cmd_time = time.monotonic()
            self._error = None
            self.cycle_ms = (time.monotonic() - t0) * 1000.0
            try:
                self._log_frame(frame, depth_info, cmd, goal_err)
            except Exception:
                log.exception("frame logging failed")
            period = self.local_period if self.tier == "local" else self.infer_period
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def _log_frame(self, frame, depth_info, cmd: NavCommand, goal_err: Optional[float]):
        self._frames += 1
        last = self.scheduler.last
        ugv_log.event(
            "frame", n=self._frames, tier=self.tier,
            model=self.depth.last_model_id,
            infer_ms=None if depth_info is None or depth_info.inference_ms is None
            else round(depth_info.inference_ms, 1),
            cycle_ms=round(self.cycle_ms, 1),
            fallback=bool(last and last.fallback_used),
            clear=None if depth_info is None else [round(float(c), 2) for c in depth_info.clearance],
            close=None if depth_info is None else round(float(depth_info.close_score), 2),
            L=round(cmd.left, 3), R=round(cmd.right, 3),
            steer=None if cmd.heading is None else round(float(cmd.heading), 2),
            goal_err=_deg(goal_err), speed=self.nav.cruise_speed, reason=cmd.reason,
        )
        cls = "local_stop" if depth_info is None and self.tier == "local" else _cmd_class(cmd)
        if cls != self._cmd_cls and cls != "drive":
            dm = self.depth.last_depth
            dm = None if dm is None or depth_info is None else dm.copy()
            clr = None if depth_info is None else list(depth_info.clearance)

            def annotate(f, dm=dm, clr=clr, hd=cmd.heading, reason=cmd.reason):
                return draw_detections(draw_depth_overlay(f, dm, clr, hd), [], reason=reason)

            ugv_log.snapshot(frame, cls, annotate=annotate)
        self._cmd_cls = cls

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
                self.stop(send_stop=True, reason="estop")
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
                    log.error("Auto: motor command failed: %s", e)
                    self.stop(send_stop=False, reason="send_error")
                    break

            time.sleep(0.02)

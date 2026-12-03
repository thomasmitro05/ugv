"""Reactive obstacle avoidance from depth + YOLO → left/right wheel speeds."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from inference.edge_depth import DepthInfo
from inference.edge_yolo import Detection


@dataclass
class NavCommand:
    left: float
    right: float
    reason: str
    threat: Optional[dict] = None


class ObstacleNavigator:
    """Cruise when clear; dodge using depth (primary) and YOLO (secondary)."""

    def __init__(self, cruise_speed: float = 0.12, max_speed: float = 0.3):
        self.cruise_speed = cruise_speed
        self.max_speed = max_speed
        # depth thresholds on closeness 0..1
        self.depth_stop = 0.72
        self.depth_slow = 0.48

    def set_speeds(self, cruise_speed: float, max_speed: Optional[float] = None):
        if max_speed is not None:
            self.max_speed = max(0.05, float(max_speed))
        self.cruise_speed = max(0.0, min(float(cruise_speed), self.max_speed))

    def compute(
        self,
        detections: Sequence[Detection],
        frame_w: int,
        frame_h: int,
        depth: Optional[DepthInfo] = None,
    ) -> NavCommand:
        if frame_w <= 0 or frame_h <= 0:
            return NavCommand(0.0, 0.0, "no frame")

        depth_cmd = self._from_depth(depth) if depth is not None else None
        yolo_cmd = self._from_yolo(detections, frame_w, frame_h)

        # Prefer stronger geometric threat; YOLO fills gaps / named objects
        if depth_cmd is not None and yolo_cmd is not None:
            d_sev = self._severity(depth_cmd)
            y_sev = self._severity(yolo_cmd)
            return depth_cmd if d_sev >= y_sev else yolo_cmd
        if depth_cmd is not None:
            return depth_cmd
        if yolo_cmd is not None:
            return yolo_cmd

        s = min(self.cruise_speed, self.max_speed)
        return NavCommand(s, s, "clear — cruise", None)

    def _severity(self, cmd: NavCommand) -> float:
        if cmd.left == 0 and cmd.right == 0:
            return 3.0
        if cmd.left * cmd.right < 0:
            return 2.5  # spin
        threat = (cmd.threat or {}).get("score", 0.0)
        return float(threat)

    def _from_depth(self, depth: DepthInfo) -> Optional[NavCommand]:
        cs = depth.center_score
        info = {
            "source": "depth",
            "score": round(depth.close_score, 3),
            "center": round(depth.center_score, 3),
            "steer": round(depth.steer_bias, 3),
        }
        spin = min(self.max_speed, max(0.08, self.cruise_speed * 0.8))
        cruise = min(self.cruise_speed, self.max_speed)

        if cs >= self.depth_stop or depth.close_score >= self.depth_stop:
            if abs(depth.steer_bias) < 0.12:
                return NavCommand(0.0, 0.0, "stop — depth close ahead", info)
            if depth.steer_bias < 0:
                return NavCommand(spin, -spin, "spin right — depth left", info)
            return NavCommand(-spin, spin, "spin left — depth right", info)

        if cs >= self.depth_slow or depth.close_score >= self.depth_slow:
            base = cruise * 0.55
            turn = 0.4 if depth.close_score >= 0.58 else 0.55
            if depth.steer_bias < -0.08:
                return NavCommand(base * turn, base, "arc right — depth", info)
            if depth.steer_bias > 0.08:
                return NavCommand(base, base * turn, "arc left — depth", info)
            return NavCommand(base * 0.45, base * 0.45, "slow — depth center", info)

        return None  # depth says clear enough; YOLO may still fire

    def _from_yolo(self, detections: Sequence[Detection], frame_w: int, frame_h: int) -> Optional[NavCommand]:
        frame_area = float(frame_w * frame_h)
        threat = self._pick_threat(detections, frame_w, frame_h, frame_area)
        if threat is None:
            return None

        d, score, nx = threat
        info = {
            "source": "yolo",
            "cls": d.cls,
            "conf": round(d.conf, 3),
            "score": round(score, 3),
            "nx": round(nx, 3),
        }

        if score >= 0.18:
            if abs(nx) < 0.15:
                return NavCommand(0.0, 0.0, f"stop — {d.cls} ahead", info)
            spin = min(self.max_speed, max(0.08, self.cruise_speed * 0.8))
            if nx < 0:
                return NavCommand(spin, -spin, f"spin right — {d.cls}", info)
            return NavCommand(-spin, spin, f"spin left — {d.cls}", info)

        base = min(self.cruise_speed, self.max_speed) * 0.7
        turn = 0.55 if score >= 0.08 else 0.35
        if nx < -0.05:
            return NavCommand(base * turn, base, f"arc right — {d.cls}", info)
        if nx > 0.05:
            return NavCommand(base, base * turn, f"arc left — {d.cls}", info)
        s = base * 0.4
        return NavCommand(s, s, f"slow — {d.cls} center", info)

    def _pick_threat(self, detections, frame_w, frame_h, frame_area):
        best = None
        best_score = 0.0
        for d in detections:
            if d.cy < frame_h * 0.25:
                continue
            area_frac = d.area / frame_area
            if area_frac < 0.015:
                continue
            bottom = min(1.0, d.y2 / frame_h)
            score = area_frac * (0.5 + 0.5 * bottom) * (0.7 + 0.3 * d.conf)
            if score > best_score:
                best_score = score
                nx = (d.cx / frame_w) * 2.0 - 1.0
                best = (d, score, nx)
        return best

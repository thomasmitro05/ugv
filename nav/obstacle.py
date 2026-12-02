"""Reactive obstacle avoidance from YOLO boxes → left/right wheel speeds."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from inference.edge_yolo import Detection


@dataclass
class NavCommand:
    left: float
    right: float
    reason: str
    threat: Optional[dict] = None


class ObstacleNavigator:
    """Go straight when clear; turn/stop when a large nearby box is in view."""

    def __init__(self, cruise_speed: float = 0.12, max_speed: float = 0.3):
        self.cruise_speed = cruise_speed
        self.max_speed = max_speed

    def set_speeds(self, cruise_speed: float, max_speed: Optional[float] = None):
        if max_speed is not None:
            self.max_speed = max(0.05, float(max_speed))
        self.cruise_speed = max(0.0, min(float(cruise_speed), self.max_speed))

    def compute(self, detections: Sequence[Detection], frame_w: int, frame_h: int) -> NavCommand:
        if frame_w <= 0 or frame_h <= 0:
            return NavCommand(0.0, 0.0, "no frame")

        frame_area = float(frame_w * frame_h)
        threat = self._pick_threat(detections, frame_w, frame_h, frame_area)
        if threat is None:
            s = min(self.cruise_speed, self.max_speed)
            return NavCommand(s, s, "clear — cruise", None)

        d, score, nx = threat
        info = {"cls": d.cls, "conf": round(d.conf, 3), "score": round(score, 3), "nx": round(nx, 3)}

        # Large / close → stop or spin away
        if score >= 0.18:
            if abs(nx) < 0.15:
                return NavCommand(0.0, 0.0, f"stop — {d.cls} ahead", info)
            spin = min(self.max_speed, max(0.08, self.cruise_speed * 0.8))
            if nx < 0:
                return NavCommand(spin, -spin, f"spin right — {d.cls}", info)
            return NavCommand(-spin, spin, f"spin left — {d.cls}", info)

        # Moderate threat → arc away while creeping
        base = min(self.cruise_speed, self.max_speed) * 0.7
        turn = 0.55 if score >= 0.08 else 0.35
        if nx < -0.05:  # left side → go right
            return NavCommand(base * turn, base, f"arc right — {d.cls}", info)
        if nx > 0.05:   # right side → go left
            return NavCommand(base, base * turn, f"arc left — {d.cls}", info)
        # centered moderate → slow creep
        s = base * 0.4
        return NavCommand(s, s, f"slow — {d.cls} center", info)

    def _pick_threat(self, detections, frame_w, frame_h, frame_area):
        best = None
        best_score = 0.0
        for d in detections:
            # Prefer objects in the lower / middle band (closer in monocular view)
            if d.cy < frame_h * 0.25:
                continue
            area_frac = d.area / frame_area
            if area_frac < 0.015:
                continue
            # Bottom-weighted score
            bottom = min(1.0, d.y2 / frame_h)
            score = area_frac * (0.5 + 0.5 * bottom) * (0.7 + 0.3 * d.conf)
            if score > best_score:
                best_score = score
                nx = (d.cx / frame_w) * 2.0 - 1.0  # -1 left … +1 right
                best = (d, score, nx)
        return best

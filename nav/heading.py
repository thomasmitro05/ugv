"""Goal heading from the chassis IMU yaw ({"T":126} → {"T":1002, "y": ...}).

When Auto starts, the current yaw becomes the goal; nav then pulls back toward
it whenever there's room. Yaw sign and units (degrees vs radians) vary between
firmware builds, so both are learned from how yaw moves while the robot turns.
"""
from __future__ import annotations

import math
import time
from typing import Optional

TRACK_WIDTH_M = 0.15     # approx distance between track centres
MIN_TURN_DIFF = 0.08     # |L-R| (m/s) needed for a sample to count as turning
LEARN_SAMPLES = 3
STALE_SEC = 1.0


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class HeadingTracker:
    def __init__(self):
        self._sign_votes = 0
        self._ratios: list[float] = []
        self._degrees_seen = False
        self.yaw: Optional[float] = None
        self._yaw_t = 0.0
        self.goal: Optional[float] = None
        self._want_goal = False

    @property
    def ready(self) -> bool:
        return len(self._ratios) >= LEARN_SAMPLES and self._sign_votes != 0

    @property
    def degrees(self) -> bool:
        if self._degrees_seen:
            return True
        if not self._ratios:
            return False
        r = sorted(self._ratios)[len(self._ratios) // 2]
        return r > 8.0  # degrees read ~57x larger than radians

    def start(self):
        """Lock the goal to the next yaw reading."""
        self.goal = None
        self._want_goal = True

    def stop(self):
        self.goal = None
        self._want_goal = False

    def on_yaw(self, y: float, cmd_left: float, cmd_right: float, now: Optional[float] = None):
        now = time.monotonic() if now is None else now
        if abs(y) > 3.3:
            self._degrees_seen = True
        if self.yaw is not None and 0.05 < now - self._yaw_t < 0.6:
            diff = cmd_left - cmd_right  # > 0 = turning right
            dy = y - self.yaw
            if abs(diff) >= MIN_TURN_DIFF and abs(dy) > 1e-3 and abs(dy) < 100:
                expected = abs(diff) / TRACK_WIDTH_M * (now - self._yaw_t)
                self._ratios = (self._ratios + [abs(dy) / expected])[-15:]
                vote = 1 if (dy > 0) == (diff > 0) else -1
                self._sign_votes = max(-10, min(10, self._sign_votes + vote))
        self.yaw, self._yaw_t = y, now
        if self._want_goal:
            self.goal, self._want_goal = y, False

    def error_right(self, now: Optional[float] = None) -> Optional[float]:
        """Radians the robot must turn right to face the goal (None if unknown)."""
        now = time.monotonic() if now is None else now
        if not self.ready or self.goal is None or self.yaw is None:
            return None
        if now - self._yaw_t > STALE_SEC:
            return None
        k = math.pi / 180.0 if self.degrees else 1.0
        sign = 1.0 if self._sign_votes > 0 else -1.0
        return sign * _wrap((self.goal - self.yaw) * k)

    def status(self) -> str:
        if self.yaw is None:
            return "no IMU"
        if not self.ready:
            return "learning"
        err = self.error_right()
        if err is None:
            return "no goal"
        deg = math.degrees(err)
        return "on goal" if abs(deg) < 8 else f"goal {abs(deg):.0f}° {'right' if deg > 0 else 'left'}"

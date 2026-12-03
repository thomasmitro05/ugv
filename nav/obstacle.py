"""Reactive obstacle avoidance from monocular depth → left/right wheel speeds."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from inference.edge_depth import DepthInfo


@dataclass
class NavCommand:
    left: float
    right: float
    reason: str
    threat: Optional[dict] = None


class ObstacleNavigator:
    """Cruise when clear; dodge / backup using depth only.

    YOLO is reserved for future semantic tasks (follow / find), not reactive nav.
    When something is too close to spin safely, reverse (with a turn bias toward
    open space) until the path clears enough to arc/cruise again.
    """

    def __init__(self, cruise_speed: float = 0.12, max_speed: float = 0.3):
        self.cruise_speed = cruise_speed
        self.max_speed = max_speed
        # depth thresholds on closeness 0..1 (lower = react sooner)
        self.depth_stop = 0.62
        self.depth_slow = 0.40
        self.backup_duration = 1.25  # seconds of reverse once triggered
        self._backup_until = 0.0
        self._backup_steer = 0.0  # same sign convention as depth.steer_bias

    def set_speeds(self, cruise_speed: float, max_speed: Optional[float] = None):
        if max_speed is not None:
            self.max_speed = max(0.05, float(max_speed))
        self.cruise_speed = max(0.0, min(float(cruise_speed), self.max_speed))

    def reset(self):
        """Clear backup state (call when Auto starts/stops)."""
        self._backup_until = 0.0
        self._backup_steer = 0.0

    def compute(
        self,
        frame_w: int,
        frame_h: int,
        depth: Optional[DepthInfo] = None,
    ) -> NavCommand:
        if frame_w <= 0 or frame_h <= 0:
            return NavCommand(0.0, 0.0, "no frame")

        backup = self._continue_backup(depth)
        if backup is not None:
            return backup

        depth_cmd = self._from_depth(depth) if depth is not None else None
        if depth_cmd is not None:
            return depth_cmd

        s = min(self.cruise_speed, self.max_speed)
        return NavCommand(s, s, "clear — cruise", None)

    def _rev_speed(self) -> float:
        return min(self.max_speed, max(0.08, self.cruise_speed * 0.75))

    def _backup_cmd(self, info: Optional[dict], reason: str) -> NavCommand:
        """Reverse with optional yaw toward the clearer side."""
        rev = self._rev_speed()
        sb = self._backup_steer
        if abs(sb) < 0.12:
            return NavCommand(-rev, -rev, reason, info)
        # Obstacle left (sb < 0) → open right → reverse while yawing right
        if sb < 0:
            return NavCommand(-rev, -rev * 0.3, reason.replace("backup", "backup-right", 1), info)
        return NavCommand(-rev * 0.3, -rev, reason.replace("backup", "backup-left", 1), info)

    def _start_backup(self, steer: float, info: Optional[dict], reason: str) -> NavCommand:
        now = time.monotonic()
        self._backup_until = max(self._backup_until, now + self.backup_duration)
        self._backup_steer = float(steer)
        return self._backup_cmd(info, reason)

    def _continue_backup(self, depth: Optional[DepthInfo]) -> Optional[NavCommand]:
        now = time.monotonic()
        if now >= self._backup_until:
            return None
        if depth is not None and depth.center_score < self.depth_slow and depth.close_score < self.depth_slow:
            self._backup_until = 0.0
            return None
        info = None
        if depth is not None:
            info = {
                "source": "depth",
                "score": round(depth.close_score, 3),
                "center": round(depth.center_score, 3),
                "steer": round(depth.steer_bias, 3),
            }
            self._backup_steer = depth.steer_bias
        return self._backup_cmd(info, "backup — clearing path")

    def _from_depth(self, depth: DepthInfo) -> Optional[NavCommand]:
        cs = depth.center_score
        info = {
            "source": "depth",
            "score": round(depth.close_score, 3),
            "center": round(depth.center_score, 3),
            "steer": round(depth.steer_bias, 3),
            "left": round(depth.left_score, 3),
            "right": round(depth.right_score, 3),
        }
        cruise = min(self.cruise_speed, self.max_speed)

        if cs >= self.depth_stop or depth.close_score >= self.depth_stop:
            both_sides_tight = (
                depth.left_score >= self.depth_slow and depth.right_score >= self.depth_slow
            )
            if abs(depth.steer_bias) < 0.12 or both_sides_tight:
                return self._start_backup(0.0, info, "backup — blocked ahead")
            return self._start_backup(
                depth.steer_bias, info, "backup — too close to spin"
            )

        if cs >= self.depth_slow or depth.close_score >= self.depth_slow:
            base = cruise * 0.55
            turn = 0.4 if depth.close_score >= 0.58 else 0.55
            if depth.steer_bias < -0.08:
                return NavCommand(base * turn, base, "arc right — depth", info)
            if depth.steer_bias > 0.08:
                return NavCommand(base, base * turn, "arc left — depth", info)
            return NavCommand(base * 0.45, base * 0.45, "slow — depth center", info)

        return None

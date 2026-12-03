"""Reactive obstacle avoidance from monocular depth → left/right wheel speeds."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Optional

from inference.edge_depth import DepthInfo


@dataclass
class NavCommand:
    left: float
    right: float
    reason: str
    threat: Optional[dict] = None


class ObstacleNavigator:
    """Cruise when clear; dodge / short backup using depth only.

    Backup is a fixed-length maneuver (not extended every frame). After backing,
    the robot spins toward open space, then cooldown before another backup so it
    cannot reverse forever on the same obstacle.
    """

    def __init__(self, cruise_speed: float = 0.12, max_speed: float = 0.3):
        self.cruise_speed = cruise_speed
        self.max_speed = max_speed
        # Obstacle score 0..1 = sticks up above the empty floor × how near it is.
        self.depth_stop = 0.70
        self.depth_slow = 0.45
        # Above this raw score, stop immediately without waiting for confirmation
        self.depth_stop_now = 0.90
        # Tracks stall below ~0.05 m/s, so slow/arc never go under this
        self.min_forward = 0.06
        self.backup_duration = 0.85
        self.turn_after_backup = 1.1
        self.backup_cooldown = 2.5
        self._backup_until = 0.0
        self._turn_until = 0.0
        self._backup_cooldown_until = 0.0
        self._backup_steer = 0.0
        self._hist: deque = deque(maxlen=2)
        self._stop_streak = 0
        self._stop_confirmed = False

    def set_speeds(self, cruise_speed: float, max_speed: Optional[float] = None):
        if max_speed is not None:
            self.max_speed = max(0.05, float(max_speed))
        self.cruise_speed = max(0.0, min(float(cruise_speed), self.max_speed))

    def reset(self):
        """Clear escape state (call when Auto starts/stops)."""
        self._backup_until = 0.0
        self._turn_until = 0.0
        self._backup_cooldown_until = 0.0
        self._backup_steer = 0.0
        self._hist.clear()
        self._stop_streak = 0

    def _smooth(self, depth: DepthInfo) -> DepthInfo:
        """Average scores over the last couple of frames so one noisy frame
        can't trigger a spin/backup."""
        self._hist.append(depth)
        n = len(self._hist)
        avg = lambda attr: sum(getattr(d, attr) for d in self._hist) / n
        return replace(
            depth,
            close_score=avg("close_score"),
            left_score=avg("left_score"),
            center_score=avg("center_score"),
            right_score=avg("right_score"),
            steer_bias=avg("steer_bias"),
        )

    def compute(
        self,
        frame_w: int,
        frame_h: int,
        depth: Optional[DepthInfo] = None,
    ) -> NavCommand:
        if frame_w <= 0 or frame_h <= 0:
            return NavCommand(0.0, 0.0, "no frame")

        now = time.monotonic()
        raw_close = depth.close_score if depth is not None else 0.0
        if depth is not None:
            depth = self._smooth(depth)
            self._backup_steer = depth.steer_bias
            if depth.close_score >= self.depth_stop:
                self._stop_streak += 1
            else:
                self._stop_streak = 0
        self._stop_confirmed = raw_close >= self.depth_stop_now or self._stop_streak >= 2

        # Fixed-length backup (does not re-arm every frame)
        if now < self._backup_until:
            info = self._info(depth)
            return self._backup_cmd(info, "backup — clearing path")

        # Then spin toward open side before trying forward again
        if now < self._turn_until:
            info = self._info(depth)
            return self._spin_cmd(info, "spin after backup")

        depth_cmd = self._from_depth(depth, now) if depth is not None else None
        if depth_cmd is not None:
            return depth_cmd

        s = min(self.cruise_speed, self.max_speed)
        return NavCommand(s, s, "clear — cruise", None)

    def _info(self, depth: Optional[DepthInfo]) -> Optional[dict]:
        if depth is None:
            return None
        return {
            "source": "depth",
            "score": round(depth.close_score, 3),
            "center": round(depth.center_score, 3),
            "steer": round(depth.steer_bias, 3),
            "left": round(depth.left_score, 3),
            "right": round(depth.right_score, 3),
        }

    def _rev_speed(self) -> float:
        return min(self.max_speed, max(0.08, self.cruise_speed * 0.75))

    def _spin_speed(self) -> float:
        return min(self.max_speed, max(0.08, self.cruise_speed * 0.8))

    def _backup_cmd(self, info: Optional[dict], reason: str) -> NavCommand:
        rev = self._rev_speed()
        sb = self._backup_steer
        if abs(sb) < 0.12:
            return NavCommand(-rev, -rev, reason, info)
        if sb < 0:
            return NavCommand(-rev, -rev * 0.3, "backup-right — clearing path", info)
        return NavCommand(-rev * 0.3, -rev, "backup-left — clearing path", info)

    def _spin_cmd(self, info: Optional[dict], reason: str) -> NavCommand:
        spin = self._spin_speed()
        sb = self._backup_steer
        # Prefer last known open side; default spin right if unknown
        if sb > 0.08:
            return NavCommand(-spin, spin, f"{reason} left", info)
        return NavCommand(spin, -spin, f"{reason} right", info)

    def _arm_backup(self, steer: float, info: Optional[dict], reason: str, now: float) -> NavCommand:
        """Start one backup + turn cycle; cooldown prevents infinite reverse."""
        self._backup_steer = float(steer)
        self._backup_until = now + self.backup_duration
        self._turn_until = self._backup_until + self.turn_after_backup
        self._backup_cooldown_until = self._turn_until + self.backup_cooldown
        return self._backup_cmd(info, reason)

    def _from_depth(self, depth: DepthInfo, now: float) -> Optional[NavCommand]:
        cs = depth.center_score
        info = self._info(depth)
        cruise = min(self.cruise_speed, self.max_speed)
        spin = self._spin_speed()

        blocked = cs >= self.depth_stop or depth.close_score >= self.depth_stop
        if blocked and self._stop_confirmed:
            # Still in cooldown after a backup → spin/arc, do not reverse again yet
            if now < self._backup_cooldown_until:
                if abs(depth.steer_bias) < 0.12:
                    return NavCommand(spin, -spin, "spin — still blocked (cooldown)", info)
                if depth.steer_bias < 0:
                    return NavCommand(spin, -spin, "spin right — cooldown", info)
                return NavCommand(-spin, spin, "spin left — cooldown", info)

            both_sides_tight = (
                depth.left_score >= self.depth_slow and depth.right_score >= self.depth_slow
            )
            # Only back up when straight-on or boxed in; otherwise spin in place
            if abs(depth.steer_bias) < 0.15 or both_sides_tight:
                return self._arm_backup(depth.steer_bias, info, "backup — blocked ahead", now)
            if depth.steer_bias < 0:
                return NavCommand(spin, -spin, "spin right — depth left", info)
            return NavCommand(-spin, spin, "spin left — depth right", info)

        # Also covers an unconfirmed stop: ease off instead of spinning
        if blocked or cs >= self.depth_slow or depth.close_score >= self.depth_slow:
            fwd = min(cruise, max(self.min_forward, cruise * 0.6))
            inner = fwd * 0.35
            if depth.steer_bias < -0.08:
                return NavCommand(fwd, inner, "arc right — depth", info)
            if depth.steer_bias > 0.08:
                return NavCommand(inner, fwd, "arc left — depth", info)
            return NavCommand(fwd, fwd, "slow — depth center", info)

        return None

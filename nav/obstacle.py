"""Reactive obstacle avoidance from depth + YOLO → left/right wheel speeds."""
from __future__ import annotations

import time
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
    """Cruise when clear; dodge using depth (primary) and YOLO (secondary).

    When something is too close ahead to spin safely, reverse (with a turn
    bias toward open space) until the path clears enough to arc/cruise again.
    """

    def __init__(self, cruise_speed: float = 0.12, max_speed: float = 0.3):
        self.cruise_speed = cruise_speed
        self.max_speed = max_speed
        # depth thresholds on closeness 0..1
        self.depth_stop = 0.72
        self.depth_slow = 0.48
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
        detections: Sequence[Detection],
        frame_w: int,
        frame_h: int,
        depth: Optional[DepthInfo] = None,
    ) -> NavCommand:
        if frame_w <= 0 or frame_h <= 0:
            return NavCommand(0.0, 0.0, "no frame")

        # Finish an in-progress backup before other behaviors (unless cleared)
        backup = self._continue_backup(depth)
        if backup is not None:
            return backup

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
        if cmd.left < 0 and cmd.right < 0:
            return 2.8  # backup
        if cmd.left * cmd.right < 0:
            return 2.5  # spin
        threat = (cmd.threat or {}).get("score", 0.0)
        return float(threat)

    def _rev_speed(self) -> float:
        return min(self.max_speed, max(0.08, self.cruise_speed * 0.75))

    def _backup_cmd(self, info: Optional[dict], reason: str) -> NavCommand:
        """Reverse with optional yaw toward the clearer side (open = opposite of obstacle)."""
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
        # Extend while still blocked so we keep backing until space opens
        self._backup_until = max(self._backup_until, now + self.backup_duration)
        self._backup_steer = float(steer)
        return self._backup_cmd(info, reason)

    def _continue_backup(self, depth: Optional[DepthInfo]) -> Optional[NavCommand]:
        now = time.monotonic()
        if now >= self._backup_until:
            return None
        # Early exit if the forward zone is no longer critically blocked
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

        # Too close to spin in place safely → reverse (biased toward open side)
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
            # Large / near threat: reverse instead of freeze or spin-into-it
            steer = nx  # object on left (nx<0) → backup-right
            if abs(nx) < 0.15:
                return self._start_backup(0.0, info, f"backup — {d.cls} ahead")
            return self._start_backup(steer, info, f"backup — {d.cls} too close")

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

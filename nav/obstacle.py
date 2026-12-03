"""Reactive gap-following nav from per-direction floor clearance.

The camera image is split into vertical strips; each strip reports how far up
the clear floor reaches (0 = obstacle at the bumper, 1 = clear to the look-ahead
line). Every frame the robot picks the most open heading that is wide enough for
its body, preferring straight ahead and the heading it already has, and steers
smoothly toward it. It only backs up when something is at the bumper straight
ahead or every direction is blocked.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from inference.edge_depth import DepthInfo


@dataclass
class NavCommand:
    left: float
    right: float
    reason: str
    threat: Optional[dict] = None
    heading: Optional[float] = None  # -1 full left … +1 full right


class ObstacleNavigator:
    def __init__(self, cruise_speed: float = 0.12, max_speed: float = 0.3):
        self.cruise_speed = cruise_speed
        self.max_speed = max_speed
        # Clearance thresholds (0..1, the green line on the camera overlay)
        self.touch = 0.15        # straight ahead this blocked → back up
        self.stuck = 0.45        # a heading needs at least this to drive into
        self.go_full = 0.85      # at/above this, full cruise speed
        # Robot half-width as a fraction of image width: wide at the bumper,
        # narrow at the look-ahead line (perspective)
        self.body_half_near = 0.55
        self.body_half_far = 0.125
        self.cam_half_fov = 0.87  # rad (~100° horizontal FOV): maps goal error to image position
        # Turning back to the goal in open space: a capped turn rate (rad/s),
        # independent of speed, so ~0.6 s of latency doesn't cause overshoot
        self.goal_gain = 1.0
        self.goal_max_rate = 0.7
        self.track_width = 0.15
        self.prefer_straight = 0.25
        self.prefer_current = 0.15
        self.steer_gain = 0.9
        self.min_forward = 0.06  # tracks stall below ~0.05 m/s
        self.backup_duration = 0.7
        self.escape_max = 3.0    # max pivot after a boxed-in backup
        # The camera can't see beside the robot: after a near obstacle was at a
        # frame edge, don't steer back toward that side until the body has
        # driven past it, and keep turns gentle meanwhile (a hard turn swings
        # the tracked body's rear corner into it).
        self.edge_strips = 3
        self.pass_dist = 0.3     # m driven past an edge obstacle before turning back freely
        self.pass_max_steer = 0.4
        # Beyond the image edge is unknown: count it as only partly clear, so
        # the robot turns through directions it can see instead of blind.
        self.unseen_clear = 0.85
        self._backup_until = 0.0
        self._escape_until = 0.0
        self._escape_dir = 1.0
        self._heading = 0.0
        self._side_left = {-1: 0.0, 1: 0.0}
        self._last_t = 0.0
        self._last_fwd = 0.0
        self._hist: deque = deque(maxlen=2)

    def set_speeds(self, cruise_speed: float, max_speed: Optional[float] = None):
        self.cruise_speed = cruise_speed
        if max_speed is not None:
            self.max_speed = max_speed

    def reset(self):
        self._backup_until = 0.0
        self._escape_until = 0.0
        self._heading = 0.0
        self._side_left = {-1: 0.0, 1: 0.0}
        self._last_t = 0.0
        self._last_fwd = 0.0
        self._hist.clear()

    def _fit(self, clear: np.ndarray) -> np.ndarray:
        """Clearance a heading offers the whole body. Walking outward from the
        bumper, the body (wide when near, narrow when far) must fit at every
        distance; the first distance where it doesn't ends that heading."""
        n = len(clear)
        pad = n
        padded = np.concatenate([np.full(pad, self.unseen_clear), clear, np.full(pad, self.unseen_clear)])
        out = np.ones(n)
        alive = np.ones(n, dtype=bool)
        prev = 0.0
        for c in np.linspace(0.05, 1.0, 20):
            # Perspective: apparent body width shrinks quickly with distance
            half = (self.body_half_far + (self.body_half_near - self.body_half_far) * (1 - c) ** 2) * n
            k = int(half)
            for i in np.flatnonzero(alive):
                if padded[pad + i - k:pad + i + k + 1].min() < c:
                    alive[i] = False
                    out[i] = prev
            prev = c
        return out

    def _reverse(self, info: dict, reason: str) -> NavCommand:
        v = -max(self.min_forward, min(self.cruise_speed, 0.12))
        return NavCommand(v, v, reason, info)

    def _pivot(self, direction: float, info: dict, reason: str, heading=None) -> NavCommand:
        s = min(self.max_speed, max(0.08, self.cruise_speed * 0.8))
        return NavCommand(s * direction, -s * direction, reason, info, heading)

    def compute(
        self,
        frame_w: int,
        frame_h: int,
        depth: Optional[DepthInfo] = None,
        goal_err: Optional[float] = None,
    ) -> NavCommand:
        """goal_err: radians to turn right to face the goal heading (None = just go straight)."""
        now = time.monotonic()
        # Forward distance since last decision, from the command that was driving
        dt = min(1.0, now - self._last_t) if self._last_t else 0.0
        self._driven = max(0.0, self._last_fwd) * dt
        self._last_t = now
        cmd = self._decide(frame_w, frame_h, depth, goal_err)
        self._last_fwd = (cmd.left + cmd.right) / 2.0
        return cmd

    def _decide(self, frame_w, frame_h, depth, goal_err) -> NavCommand:
        if frame_w <= 0 or frame_h <= 0:
            return NavCommand(0.0, 0.0, "no frame")
        if depth is None or not depth.clearance:
            return NavCommand(0.0, 0.0, "no depth")
        now = time.monotonic()

        raw = np.asarray(depth.clearance, dtype=np.float32)
        if self._hist and len(self._hist[-1]) != len(raw):
            self._hist.clear()
        self._hist.append(raw)
        # Smoothed view picks headings (ignores one-frame flicker); the safe view
        # reacts to a closer obstacle on the first frame and drives speed/backup.
        clear = np.mean(self._hist, axis=0)
        safe = np.minimum(clear, raw)
        n = len(clear)
        fit = self._fit(clear)
        fit_safe = self._fit(safe)
        angles = (np.arange(n) + 0.5) / n * 2.0 - 1.0
        ahead = float(fit[n // 2])
        ahead_safe = float(fit_safe[n // 2])
        info = {"clearance": [round(float(c), 2) for c in clear], "ahead": round(ahead_safe, 2)}

        # Faster cruise → react from farther away (latency is ~0.6-1 s on the Pi)
        sf = float(np.clip((self.cruise_speed - 0.1) / 0.2, 0.0, 1.0))
        touch = self.touch + 0.10 * sf
        stuck = self.stuck + 0.15 * sf
        go_full = min(0.98, self.go_full + 0.10 * sf)

        k = self.edge_strips
        for side, strips in ((-1, clear[:k]), (1, clear[-k:])):
            if strips.min() < stuck:
                self._side_left[side] = self.pass_dist
            else:
                self._side_left[side] = max(0.0, self._side_left[side] - self._driven)
        passing = [s for s in (-1, 1) if self._side_left[s] > 0]

        if now < self._backup_until:
            return self._reverse(info, "backing up")

        if now < self._escape_until:
            if ahead < stuck:
                return self._pivot(self._escape_dir, info, "escape — turning to open side",
                                   self._escape_dir)
            self._escape_until = 0.0

        if ahead_safe < touch:
            if ahead >= touch:  # only this frame says so: stop now, confirm next frame
                return NavCommand(0.0, 0.0, "stop — checking obstacle", info)
            self._backup_until = now + self.backup_duration
            return self._reverse(info, "backup — obstacle at bumper")

        # Preferred direction: the goal heading if known, else straight ahead
        center = 0.0
        if goal_err is not None:
            center = float(np.clip(goal_err / self.cam_half_fov, -1.0, 1.0))
        score = fit - self.prefer_straight * np.abs(angles - center) \
            - self.prefer_current * np.abs(angles - self._heading)
        # Progress past each edge obstacle: 0 = just lost sight of it, 1 = body clear
        progress = {s: 1.0 - self._side_left[s] / self.pass_dist for s in passing}
        for s in passing:
            score[np.sign(angles) == s] -= 0.5 * (1.0 - progress[s])
        best = int(np.argmax(score))
        best_fit = float(fit[best])

        if best_fit < stuck:
            self._escape_dir = 1.0 if clear[n // 2:].mean() >= clear[:n // 2].mean() else -1.0
            self._backup_until = now + self.backup_duration
            self._escape_until = self._backup_until + self.escape_max
            self._heading = 0.0
            return self._reverse(info, "backup — boxed in")

        a = float(angles[best])
        toward_goal = best == int(np.argmin(np.abs(angles - center)))
        if toward_goal:
            a = center
        self._heading = a
        if ahead < stuck:
            d = 1.0 if a > 0 else -1.0
            return self._pivot(d, info, f"pivot {'right' if d > 0 else 'left'} toward gap", a)

        room = min(float(fit_safe[best]), ahead_safe)
        frac = float(np.clip((room - stuck) / (go_full - stuck), 0, 1))
        v = min(self.max_speed, max(self.min_forward, self.cruise_speed * frac))
        if toward_goal and goal_err is not None:
            rate = float(np.clip(self.goal_gain * goal_err, -self.goal_max_rate, self.goal_max_rate))
            a = float(np.clip(rate * self.track_width / (2 * v * self.steer_gain), -1.0, 1.0))
        steer = a
        for s in passing:
            # Turning away swings the rear corner into it; turning toward it
            # swings the front corner in. Allow the turn back to grow as the body clears.
            toward = self.pass_max_steer * max(0.25, progress[s])
            lo, hi = (-toward, self.pass_max_steer) if s < 0 else (-self.pass_max_steer, toward)
            steer = float(np.clip(steer, lo, hi))
        g = self.steer_gain * steer
        left = float(np.clip(v * (1 + g), -self.max_speed, self.max_speed))
        right = float(np.clip(v * (1 - g), -self.max_speed, self.max_speed))
        if abs(steer) < 0.1:
            reason = "clear — cruise" if frac >= 1.0 else "slow — tight ahead"
        else:
            reason = f"steer {'right' if steer > 0 else 'left'} {abs(steer):.2f}"
        if passing:
            reason += " (passing " + "/".join("left" if s < 0 else "right" for s in passing) + ")"
        return NavCommand(left, right, reason, info, steer)

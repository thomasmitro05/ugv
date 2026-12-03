"""Goal heading from the chassis IMU yaw ({"T":126} → {"T":1002, "y": ...}).

When Auto starts, the current yaw becomes the goal; nav pulls back toward it
whenever there's room. Yaw sign and units (degrees vs radians) aren't
documented for this firmware, so a one-time spin calibration measures them and
saves the result (models/imu_heading.json).

Raw yaw is filtered before use: physically impossible jumps are rejected (the
fused heading can glitch when the motors disturb the magnetometer) and the
rest is lightly smoothed, so the goal error doesn't flicker.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
HEADING_CAL_PATH = ROOT / "models" / "imu_heading.json"
STALE_SEC = 2.0
MAX_RATE = 3.0       # rad/s: the robot can't turn faster than this
SMOOTH = 0.5         # EMA weight of each new reading (~0.2 s lag at 5 Hz)


def _wrap(a: float, full: float = 2 * math.pi) -> float:
    return (a + full / 2) % full - full / 2


def analyze_spin(samples: list[float]) -> tuple[Optional[dict], str]:
    """Yaw readings taken ~0.2 s apart while pivoting RIGHT → {"sign", "degrees"}."""
    if len(samples) < 4:
        return None, "too few IMU readings during the spin"
    steps = [b - a for a, b in zip(samples, samples[1:])]
    # Radians can't move more than ~1.5 per 0.2 s step; degrees routinely do
    mags = sorted(abs(s) for s in steps)
    degrees = mags[len(mags) // 2] > 1.5 or any(abs(y) > 3.3 for y in samples)
    full = 360.0 if degrees else 2 * math.pi
    total = sum(_wrap(s, full) for s in steps)
    total_rad = math.radians(total) if degrees else total
    if abs(total_rad) < math.radians(15):
        return None, f"IMU barely moved ({math.degrees(total_rad):.0f}°) — is the robot free to spin?"
    sign = 1 if total > 0 else -1
    return {"sign": sign, "degrees": degrees}, \
        f"heading calibrated ({'degrees' if degrees else 'radians'}, turned {abs(math.degrees(total_rad)):.0f}°)"


class HeadingTracker:
    def __init__(self, cal_path: Path | str | None = None):
        self.cal_path = Path(cal_path or HEADING_CAL_PATH)
        self.cal: Optional[dict] = None
        try:
            data = json.loads(self.cal_path.read_text())
            if data.get("sign") in (1, -1):
                self.cal = {"sign": int(data["sign"]), "degrees": bool(data.get("degrees"))}
        except (OSError, ValueError, TypeError):
            pass
        self.yaw: Optional[float] = None   # latest raw reading (firmware units)
        self.yaw_t = 0.0
        self.goal: Optional[float] = None  # in filtered, right-positive radians
        self._want_goal = False
        self._reset_filter()

    def _reset_filter(self):
        self._last_rad: Optional[float] = None
        self._last_t = 0.0
        self._cont = 0.0      # unwrapped heading, rad, + = turned right
        self._filt = 0.0
        self._rejects = 0
        self.rejected = 0

    @property
    def calibrated(self) -> bool:
        return self.cal is not None

    @property
    def heading(self) -> Optional[float]:
        return None if self._last_rad is None else self._filt

    def save(self, cal: dict):
        self.cal_path.parent.mkdir(parents=True, exist_ok=True)
        self.cal_path.write_text(json.dumps({**cal, "created": time.strftime("%Y-%m-%d %H:%M:%S")}))
        self.cal = cal
        self._reset_filter()

    def start(self):
        """Lock the goal to the next yaw reading."""
        self.goal = None
        self._want_goal = True

    def stop(self):
        self.goal = None
        self._want_goal = False

    def on_yaw(self, y: float, now: Optional[float] = None):
        now = time.monotonic() if now is None else now
        self.yaw, self.yaw_t = y, now
        if self.cal is None:
            return
        rad = self.cal["sign"] * (math.radians(y) if self.cal["degrees"] else y)
        if self._last_rad is None:
            self._cont = self._filt = rad
        else:
            d = _wrap(rad - self._last_rad)
            dt = max(0.05, now - self._last_t)
            if abs(d) > MAX_RATE * dt and self._rejects < 2:
                self._rejects += 1
                self.rejected += 1
                return
            self._rejects = 0
            self._cont += d
            self._filt += SMOOTH * (self._cont - self._filt)
        self._last_rad, self._last_t = rad, now
        if self._want_goal:
            self.goal, self._want_goal = self._filt, False

    def error_right(self, now: Optional[float] = None) -> Optional[float]:
        """Radians the robot must turn right to face the goal (None if unknown)."""
        now = time.monotonic() if now is None else now
        if self.cal is None or self.goal is None or self._last_rad is None:
            return None
        if now - self._last_t > STALE_SEC:
            return None
        return _wrap(self.goal - self._filt)

    def status(self) -> str:
        if self.cal is None:
            return "not calibrated"
        if self.yaw is None:
            return "no IMU"
        err = self.error_right()
        if err is None:
            return "no goal"
        deg = math.degrees(err)
        if abs(deg) < 10:
            return "on goal"
        return f"goal {5 * round(abs(deg) / 5):.0f}° {'right' if deg > 0 else 'left'}"

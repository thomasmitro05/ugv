"""Edge monocular depth via Depth Anything V2 Small ONNX (onnxruntime).

The model outputs relative inverse depth (disparity): larger = closer. Each frame
is scaled against the floor at the bottom of the image, then compared with a
calibrated empty-floor profile, so only things sticking up out of the floor
count as obstacles.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "depth_anything_v2_small.onnx"
FLOOR_BASELINE_PATH = ROOT / "models" / "floor_baseline.json"

# ImageNet normalize (HuggingFace Depth Anything preprocessing)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

# Floor strip at the bottom of the frame: always visible and always near, so
# every frame is scaled by it (keeps the floor baseline valid across rooms).
FLOOR_REF_Y0 = 0.90
FLOOR_REF_X0, FLOOR_REF_X1 = 0.30, 0.70
# Columns used to build the per-row empty-floor profile
PROFILE_X0, PROFILE_X1 = 0.20, 0.80
BASELINE_ROWS = 64
# Closeness above the floor profile that counts as a full-strength obstacle
# (lower = low objects like shoes register more strongly)
EXCESS_FULL = 0.22
# Importance gradient by estimated distance (floor-normalized closeness):
# an obstacle at this closeness or nearer gets full weight, farther ones less.
NEAR_FULL = 0.70

# Forward corridor: near-triangle (tiny tip, full base).
# Tip stays below the horizon line, where walls/bed read as false obstacles.
ZONE_Y_TOP = 0.52
ZONE_Y_BOT = 1.00
ZONE_HALF_W_TOP = 0.06
ZONE_HALF_W_BOT = 0.50
# Scoring runs on a small copy of the obstacle map
SUMMARY_W, SUMMARY_H = 160, 120
# An obstacle must cover ~10% of a row segment to count (rejects speckle,
# but small objects in the wide bottom rows still register)
ROW_PERCENTILE = 90


def _zone_ys(h: int) -> tuple[int, int]:
    y0 = int(h * ZONE_Y_TOP)
    y1 = int(h * ZONE_Y_BOT)
    return y0, max(y0 + 1, y1)


def _half_w_frac(t):
    """t=0 at top (far), t=1 at bottom (near)."""
    return ZONE_HALF_W_TOP + t * (ZONE_HALF_W_BOT - ZONE_HALF_W_TOP)


def _trap_corners(h: int, w: int) -> np.ndarray:
    """Four corners of the cyan trapezoid (int32 Nx1x2 for polylines)."""
    y0, y1 = _zone_ys(h)
    cx = 0.5 * w
    hw_top = _half_w_frac(0.0) * w
    hw_bot = _half_w_frac(1.0) * w
    pts = np.array(
        [
            [cx - hw_top, y0],
            [cx + hw_top, y0],
            [cx + hw_bot, y1],
            [cx - hw_bot, y1],
        ],
        dtype=np.int32,
    )
    return pts.reshape(-1, 1, 2)


def _floor_normalize(disp: np.ndarray) -> np.ndarray:
    """Scale disparity so the near floor strip ≈ 1.0."""
    h, w = disp.shape
    ref = disp[int(h * FLOOR_REF_Y0):, int(w * FLOOR_REF_X0):int(w * FLOOR_REF_X1)]
    r = float(np.median(ref)) if ref.size else 0.0
    if r <= 1e-6:
        r = float(disp.max())
    if r <= 1e-6:
        return np.zeros_like(disp)
    return np.clip(disp / r, 0.0, 3.0)


def _row_profile(norm: np.ndarray) -> np.ndarray:
    """Typical floor-normalized closeness per row, resampled to BASELINE_ROWS."""
    h, w = norm.shape
    cols = norm[:, int(w * PROFILE_X0):int(w * PROFILE_X1)]
    prof = np.median(cols, axis=1)
    return np.interp(
        np.linspace(0.0, 1.0, BASELINE_ROWS), np.linspace(0.0, 1.0, h), prof
    ).astype(np.float32)


def _profile_to_rows(profile: np.ndarray, h: int) -> np.ndarray:
    return np.interp(
        np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, len(profile)), profile
    ).astype(np.float32)


@dataclass
class DepthInfo:
    """Obstacle summary for navigation (higher close_score = nearer obstacle)."""
    close_score: float      # 0..1 obstacle strength in the forward corridor
    left_score: float
    center_score: float
    right_score: float
    steer_bias: float       # -1 = obstacle left → turn right, +1 = obstacle right
    inference_ms: Optional[float] = None
    map_h: int = 0
    map_w: int = 0
    floor_calibrated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _summarize(obs: np.ndarray) -> DepthInfo:
    """Score the corridor row by row: each band's score is its strongest row,
    so a small obstacle isn't averaged away by surrounding floor. Distance
    weighting is already baked into obs."""
    h, w = obs.shape
    y0, y1 = _zone_ys(h)
    ys = np.arange(y0, y1, dtype=np.float32)
    t = (ys - y0) / float(max(1, y1 - y0 - 1))  # 0 far → 1 near
    half_w = _half_w_frac(t) * w
    cx = 0.5 * w
    xs = np.arange(w, dtype=np.float32)
    mask = (xs[None, :] >= np.floor(cx - half_w)[:, None]) & (
        xs[None, :] < np.ceil(cx + half_w)[:, None]
    )
    band = np.where(mask, obs[y0:y1, :], np.nan)
    t1, t2 = w // 3, 2 * w // 3

    def band_score(a: int, b: int) -> float:
        sub = band[:, a:b]
        valid = ~np.all(np.isnan(sub), axis=1)
        if not np.any(valid):
            return 0.0
        rows = np.nanpercentile(sub[valid], ROW_PERCENTILE, axis=1)
        return float(np.clip(np.max(rows), 0.0, 1.0))

    ls, cs, rs = band_score(0, t1), band_score(t1, t2), band_score(t2, w)
    # The whole wedge is the robot's path, so the worst band decides
    close_score = max(ls, cs, rs)
    return DepthInfo(
        close_score=float(np.clip(close_score, 0, 1)),
        left_score=ls,
        center_score=cs,
        right_score=rs,
        steer_bias=float(np.clip(rs - ls, -1.0, 1.0)),
    )


class EdgeDepth:
    def __init__(
        self,
        model_name: str | Path | None = None,
        imgsz: int = 280,
        baseline_path: str | Path | None = None,
    ):
        # imgsz must be divisible by 14 for DA-V2 ViT
        self.imgsz = max(14, int(round(imgsz / 14) * 14))
        self.model_name = str(model_name or DEFAULT_MODEL)
        self.baseline_path = Path(baseline_path or FLOOR_BASELINE_PATH)
        self._session = None
        self._input_name = "pixel_values"
        self._error: Optional[str] = None
        self._floor_profile: Optional[np.ndarray] = None
        self._floor_loaded = False
        self.last_inference_ms: Optional[float] = None
        self.last_depth: Optional[np.ndarray] = None  # HxW obstacle map 0..1
        self.last_info: Optional[DepthInfo] = None

    @property
    def ready(self) -> bool:
        return self._session is not None

    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def floor_calibrated(self) -> bool:
        self._load_baseline()
        return self._floor_profile is not None

    def load(self) -> bool:
        if self._session is not None:
            return True
        if cv2 is None:
            self._error = "opencv not installed"
            return False
        try:
            import onnxruntime as ort
        except ImportError:
            self._error = "onnxruntime not installed (run ./install_pi_yolo.sh)"
            return False
        path = Path(self.model_name)
        if not path.is_file():
            alt = ROOT / self.model_name
            path = alt if alt.is_file() else path
        if not path.is_file():
            self._error = (
                f"depth model missing: {self.model_name} "
                "(run ./install_pi_yolo.sh to download)"
            )
            return False
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self._session = ort.InferenceSession(
                str(path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self.model_name = str(path)
            self._error = None
            return True
        except Exception as e:
            self._error = f"failed to load depth ONNX: {e}"
            self._session = None
            return False

    def _load_baseline(self):
        if self._floor_loaded:
            return
        self._floor_loaded = True
        try:
            data = json.loads(self.baseline_path.read_text())
            prof = np.asarray(data["rows"], dtype=np.float32)
            if prof.ndim == 1 and prof.size >= 8:
                self._floor_profile = prof
        except (OSError, ValueError, KeyError, TypeError):
            self._floor_profile = None

    def _disparity(self, frame) -> np.ndarray:
        blob = self._preprocess(frame)
        out = self._session.run(None, {self._input_name: blob})[0]
        disp = np.squeeze(out).astype(np.float32)
        if disp.ndim != 2:
            raise ValueError(f"unexpected depth shape {disp.shape}")
        return disp

    def predict(self, frame) -> Optional[DepthInfo]:
        if not self.load() or self._session is None or frame is None:
            return None
        self._load_baseline()
        t0 = time.perf_counter()
        try:
            norm = _floor_normalize(self._disparity(frame))
            if self._floor_profile is not None:
                base = _profile_to_rows(self._floor_profile, norm.shape[0])
            else:
                # Uncalibrated fallback: assume most of each row is floor
                base = np.percentile(norm, 30, axis=1).astype(np.float32)
            sticks_up = np.clip((norm - base[:, None]) / EXCESS_FULL, 0.0, 1.0)
            nearness = np.clip(norm / NEAR_FULL, 0.0, 1.0)
            obstacle = sticks_up * nearness

            h, w = frame.shape[:2]
            small = cv2.resize(obstacle, (SUMMARY_W, SUMMARY_H), interpolation=cv2.INTER_AREA)
            info = _summarize(small)
            info.map_h, info.map_w = h, w
            info.floor_calibrated = self._floor_profile is not None
            info.inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.last_inference_ms = info.inference_ms
            self.last_depth = cv2.resize(obstacle, (w, h), interpolation=cv2.INTER_LINEAR)
            self.last_info = info
            self._error = None
            return info
        except Exception as e:
            self._error = str(e)
            return None

    def calibrate_floor(self, frames: Sequence) -> tuple[bool, str]:
        """Record the empty-floor profile from frames of clear floor and save it."""
        if not self.load() or self._session is None:
            return False, self._error or "depth model not loaded"
        profiles = []
        for f in frames:
            if f is None:
                continue
            try:
                profiles.append(_row_profile(_floor_normalize(self._disparity(f))))
            except Exception as e:
                return False, f"calibration failed: {e}"
        if not profiles:
            return False, "no camera frames for calibration"
        prof = np.median(np.stack(profiles), axis=0).astype(np.float32)
        try:
            self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
            self.baseline_path.write_text(json.dumps({
                "rows": [round(float(v), 4) for v in prof],
                "frames": len(profiles),
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            }))
        except OSError as e:
            return False, f"could not save floor baseline: {e}"
        self._floor_profile = prof
        self._floor_loaded = True
        return True, f"floor calibrated from {len(profiles)} frames"

    def _preprocess(self, frame) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.imgsz, self.imgsz), interpolation=cv2.INTER_CUBIC)
        x = resized.astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        x = x.transpose(2, 0, 1)[None, ...]
        return np.ascontiguousarray(x, dtype=np.float32)


def draw_depth_overlay(frame, close_map: Optional[np.ndarray], alpha: float = 0.35):
    if cv2 is None or frame is None or close_map is None:
        return frame
    h, w = frame.shape[:2]
    heat = (np.clip(close_map, 0, 1) * 255).astype(np.uint8)
    if heat.shape[:2] != (h, w):
        heat = cv2.resize(heat, (w, h))
    color = cv2.applyColorMap(heat, cv2.COLORMAP_TURBO)
    out = cv2.addWeighted(frame, 1.0 - alpha, color, alpha, 0)
    cv2.polylines(out, [_trap_corners(h, w)], isClosed=True, color=(0, 255, 255), thickness=2)
    return out

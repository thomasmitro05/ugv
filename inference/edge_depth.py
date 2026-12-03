"""Edge monocular depth via Depth Anything V2 Small ONNX (onnxruntime)."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "depth_anything_v2_small.onnx"

# ImageNet normalize (HuggingFace Depth Anything preprocessing)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

# Forward corridor: near-triangle (tiny tip, full base).
# Low camera: collision-range objects sit mid-frame, so the tip must reach
# higher than a naive "~10in" band or we ignore cans until we hit them.
# Bottom = near (high weight); top = far (low weight).
ZONE_Y_TOP = 0.32       # tip reaches mid/upper so close obstacles are inside
ZONE_Y_BOT = 1.00
ZONE_HALF_W_TOP = 0.06  # ~12% width at tip
ZONE_HALF_W_BOT = 0.50  # full width at bumper
ZONE_WEIGHT_TOP = 0.15  # far tip counts little
ZONE_WEIGHT_BOT = 1.00  # near base dominates


def _zone_ys(h: int) -> tuple[int, int]:
    y0 = int(h * ZONE_Y_TOP)
    y1 = int(h * ZONE_Y_BOT)
    return y0, max(y0 + 1, y1)


def _half_w_frac(t: float) -> float:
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


@dataclass
class DepthInfo:
    """Relative depth summary for navigation (higher close_score = nearer obstacle)."""
    close_score: float      # 0..1 in forward danger zone
    left_score: float
    center_score: float
    right_score: float
    steer_bias: float       # -1 = obstacle left → turn right, +1 = obstacle right
    inference_ms: Optional[float] = None
    map_h: int = 0
    map_w: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EdgeDepth:
    def __init__(self, model_name: str | Path | None = None, imgsz: int = 280):
        # imgsz must be divisible by 14 for DA-V2 ViT
        self.imgsz = max(14, int(round(imgsz / 14) * 14))
        self.model_name = str(model_name or DEFAULT_MODEL)
        self._session = None
        self._input_name = "pixel_values"
        self._error: Optional[str] = None
        self.last_inference_ms: Optional[float] = None
        self.last_depth: Optional[np.ndarray] = None  # HxW float32 closeness 0..1
        self.last_info: Optional[DepthInfo] = None

    @property
    def ready(self) -> bool:
        return self._session is not None

    @property
    def error(self) -> Optional[str]:
        return self._error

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

    def predict(self, frame) -> Optional[DepthInfo]:
        if not self.load() or self._session is None or frame is None:
            return None
        t0 = time.perf_counter()
        try:
            blob = self._preprocess(frame)
            out = self._session.run(None, {self._input_name: blob})[0]
            depth = np.squeeze(out).astype(np.float32)
            if depth.ndim != 2:
                self._error = f"unexpected depth shape {depth.shape}"
                return None
            # DA-V2: larger ≈ farther → convert to closeness 0..1
            dmin, dmax = float(depth.min()), float(depth.max())
            if dmax - dmin < 1e-6:
                close = np.zeros_like(depth)
            else:
                farness = (depth - dmin) / (dmax - dmin)
                close = 1.0 - farness
            # resize closeness map to frame size for overlay / ROI
            h, w = frame.shape[:2]
            close_full = cv2.resize(close, (w, h), interpolation=cv2.INTER_LINEAR)
            info = self._summarize(close_full)
            info.inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.last_inference_ms = info.inference_ms
            self.last_depth = close_full
            self.last_info = info
            self._error = None
            return info
        except Exception as e:
            self._error = str(e)
            return None

    def _preprocess(self, frame) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.imgsz, self.imgsz), interpolation=cv2.INTER_CUBIC)
        x = resized.astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        x = x.transpose(2, 0, 1)[None, ...]
        return np.ascontiguousarray(x, dtype=np.float32)

    def _summarize(self, close: np.ndarray) -> DepthInfo:
        """Score a trapezoid corridor: wide near, narrow far; near rows weigh more."""
        h, w = close.shape
        y0, y1 = _zone_ys(h)
        zone_h = y1 - y0
        if zone_h <= 0 or w <= 0:
            return DepthInfo(0, 0, 0, 0, 0, map_h=h, map_w=w)

        ys = np.arange(y0, y1, dtype=np.float32)
        t = (ys - y0) / float(max(1, zone_h - 1))  # 0 far → 1 near
        half_w = _half_w_frac(t) * w
        cx = 0.5 * w
        x_left = np.clip(np.floor(cx - half_w).astype(np.int32), 0, w - 1)
        x_right = np.clip(np.ceil(cx + half_w).astype(np.int32), 0, w)

        # Row weights: far (top) lighter, near (bottom) heavier
        row_w = ZONE_WEIGHT_TOP + t * (ZONE_WEIGHT_BOT - ZONE_WEIGHT_TOP)

        xs = np.arange(w, dtype=np.int32)
        # Broadcast mask: (zone_h, w)
        mask = (xs[None, :] >= x_left[:, None]) & (xs[None, :] < x_right[:, None])
        band = close[y0:y1, :]
        weights = np.where(mask, row_w[:, None], 0.0).astype(np.float32)

        # Left / center / right by x thirds of the full frame (corridor still masked)
        t1, t2 = w // 3, 2 * w // 3

        def band_score(x0b: int, x1b: int) -> float:
            """High percentile of closeness in-mask so a solid obstacle isn't diluted by floor."""
            m = weights[:, x0b:x1b].ravel()
            v = band[:, x0b:x1b].ravel()
            sel = m > 0
            if not np.any(sel):
                return 0.0
            vv = v[sel]
            ww = m[sel]
            # Approximate weighted 90th percentile via top weighted mass
            order = np.argsort(vv)
            vv, ww = vv[order], ww[order]
            cdf = np.cumsum(ww)
            total = float(cdf[-1])
            if total < 1e-6:
                return 0.0
            idx = int(np.searchsorted(cdf, 0.90 * total))
            idx = min(idx, len(vv) - 1)
            return float(np.clip(vv[idx], 0.0, 1.0))

        ls = band_score(0, t1)
        cs = band_score(t1, t2)
        rs = band_score(t2, w)
        close_score = max(cs, 0.25 * ls + 0.5 * cs + 0.25 * rs)
        steer = float(np.clip(rs - ls, -1.0, 1.0))
        return DepthInfo(
            close_score=float(np.clip(close_score, 0, 1)),
            left_score=float(ls),
            center_score=float(cs),
            right_score=float(rs),
            steer_bias=steer,
            map_h=h,
            map_w=w,
        )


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

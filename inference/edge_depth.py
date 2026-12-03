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
        h, w = close.shape
        # Danger zone (fractions of frame): tune here + matching rectangle in draw_depth_overlay
        # Cap bottom at 0.90 to reduce near-floor dominating the score
        y0, y1 = int(h * 0.45), int(h * 0.90)
        x0, x1 = 0, w
        zone = close[y0:y1, x0:x1]
        if zone.size == 0:
            return DepthInfo(0, 0, 0, 0, 0, map_h=h, map_w=w)
        thirds = max(1, zone.shape[1] // 3)
        left = zone[:, :thirds]
        center = zone[:, thirds:2 * thirds]
        right = zone[:, 2 * thirds:]

        def score(roi: np.ndarray) -> float:
            # 75th percentile: less sensitive to a few near-floor pixels than 85th
            return float(np.percentile(roi, 75))

        ls, cs, rs = score(left), score(center), score(right)
        close_score = max(cs, 0.5 * (ls + rs) * 0.5 + 0.5 * cs)
        # steer away from the more-blocked side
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
    # danger zone outline
    cv2.rectangle(out, (0, int(h * 0.45)), (w - 1, int(h * 0.90)), (0, 255, 255), 1)
    return out

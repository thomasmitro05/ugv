"""Edge-tier YOLO inference on the Pi via ONNX Runtime (no PyTorch/CUDA)."""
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
DEFAULT_MODEL = ROOT / "models" / "yolo11n.onnx"

COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


@dataclass
class Detection:
    cls: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)


DEFAULT_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "bench", "backpack",
    "umbrella", "handbag", "suitcase", "bottle", "cup", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush", "sports ball",
}


def _letterbox(im, size: int):
    h, w = im.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


class EdgeYOLO:
    def __init__(
        self,
        model_name: str | Path | None = None,
        conf: float = 0.45,
        imgsz: int = 320,
        classes: Optional[set[str]] = None,
        iou: float = 0.45,
    ):
        self.model_name = str(model_name or DEFAULT_MODEL)
        self.conf = conf
        self.imgsz = imgsz
        self.iou = iou
        self.classes = classes if classes is not None else set(DEFAULT_CLASSES)
        self._session = None
        self._input_name = None
        self._error: Optional[str] = None
        self.last_inference_ms: Optional[float] = None
        self.last_detections: list[Detection] = []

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
            self._error = f"model not found: {self.model_name} (expected models/yolo11n.onnx)"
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
            self._error = f"failed to load ONNX model: {e}"
            self._session = None
            return False

    def predict(self, frame) -> list[Detection]:
        if not self.load() or self._session is None or frame is None:
            self.last_detections = []
            return []
        t0 = time.perf_counter()
        try:
            img, r, pad_x, pad_y = _letterbox(frame, self.imgsz)
            blob = img[:, :, ::-1].transpose(2, 0, 1)  # BGR→RGB, HWC→CHW
            blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0
            blob = blob[None, ...]
            out = self._session.run(None, {self._input_name: blob})[0]
            dets = self._decode(out, frame.shape[1], frame.shape[0], r, pad_x, pad_y)
        except Exception as e:
            self._error = str(e)
            self.last_detections = []
            return []
        self.last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self.last_detections = dets
        self._error = None
        return dets

    def _decode(self, out, orig_w, orig_h, r, pad_x, pad_y) -> list[Detection]:
        # Ultralytics YOLO11 onnx: (1, 4+nc, n) → (n, 4+nc)
        pred = np.squeeze(out)
        if pred.ndim != 2:
            return []
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        boxes = pred[:, :4]
        scores = pred[:, 4:]
        cls_ids = scores.argmax(axis=1)
        confs = scores.max(axis=1)
        keep = confs >= self.conf
        boxes, confs, cls_ids = boxes[keep], confs[keep], cls_ids[keep]
        if len(confs) == 0:
            return []

        # cxcywh → xyxy in letterbox space
        xyxy = np.empty_like(boxes)
        xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
        xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

        # undo letterbox
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad_x) / r
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad_y) / r
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, orig_w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, orig_h)

        # cv2 NMS expects [x,y,w,h]
        wh = np.column_stack([xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]])
        nms_boxes = np.column_stack([xyxy[:, 0], xyxy[:, 1], wh[:, 0], wh[:, 1]]).tolist()
        idxs = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), self.conf, self.iou)
        if idxs is None or len(idxs) == 0:
            return []
        idxs = np.array(idxs).reshape(-1)

        dets: list[Detection] = []
        for i in idxs:
            cid = int(cls_ids[i])
            name = COCO80[cid] if 0 <= cid < len(COCO80) else str(cid)
            if self.classes and name not in self.classes:
                continue
            x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
            dets.append(Detection(name, float(confs[i]), x1, y1, x2, y2))
        return dets


def draw_detections(frame, detections: list[Detection], reason: str = ""):
    if cv2 is None or frame is None:
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (int(w * 0.2), int(h * 0.35)), (int(w * 0.8), h - 2), (80, 80, 80), 1)
    for d in detections:
        p1 = (int(d.x1), int(d.y1))
        p2 = (int(d.x2), int(d.y2))
        cv2.rectangle(out, p1, p2, (0, 180, 255), 2)
        label = f"{d.cls} {d.conf:.2f}"
        cv2.putText(out, label, (p1[0], max(16, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 255), 1, cv2.LINE_AA)
    if reason:
        cv2.putText(out, reason, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 220, 40), 2, cv2.LINE_AA)
    return out

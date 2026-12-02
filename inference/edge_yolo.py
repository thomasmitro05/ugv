"""Edge-tier YOLO inference (runs on the Pi)."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Optional

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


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


# Indoor / course-relevant COCO classes (stock YOLO)
DEFAULT_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "bench",
    "backpack",
    "umbrella",
    "handbag",
    "suitcase",
    "bottle",
    "cup",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
    "sports ball",
}


class EdgeYOLO:
    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        conf: float = 0.45,
        imgsz: int = 320,
        classes: Optional[set[str]] = None,
    ):
        self.model_name = model_name
        self.conf = conf
        self.imgsz = imgsz
        self.classes = classes if classes is not None else set(DEFAULT_CLASSES)
        self._model = None
        self._error: Optional[str] = None
        self.last_inference_ms: Optional[float] = None
        self.last_detections: list[Detection] = []

    @property
    def ready(self) -> bool:
        return self._model is not None

    @property
    def error(self) -> Optional[str]:
        return self._error

    def load(self) -> bool:
        if self._model is not None:
            return True
        try:
            from ultralytics import YOLO
        except ImportError:
            self._error = "ultralytics not installed (pip install ultralytics)"
            return False
        try:
            self._model = YOLO(self.model_name)
            self._error = None
            return True
        except Exception as e:
            self._error = f"failed to load {self.model_name}: {e}"
            self._model = None
            return False

    def predict(self, frame) -> list[Detection]:
        if not self.load() or self._model is None or frame is None:
            self.last_detections = []
            return []
        t0 = time.perf_counter()
        try:
            results = self._model.predict(
                source=frame,
                conf=self.conf,
                imgsz=self.imgsz,
                verbose=False,
            )
        except Exception as e:
            self._error = str(e)
            self.last_detections = []
            return []
        self.last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        dets: list[Detection] = []
        if not results:
            self.last_detections = dets
            return dets
        r0 = results[0]
        names = r0.names or {}
        if r0.boxes is None:
            self.last_detections = dets
            return dets
        for box in r0.boxes:
            try:
                cls_id = int(box.cls[0])
                name = str(names.get(cls_id, cls_id))
                if self.classes and name not in self.classes:
                    continue
                conf = float(box.conf[0])
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                dets.append(Detection(name, conf, x1, y1, x2, y2))
            except Exception:
                continue
        self.last_detections = dets
        self._error = None
        return dets


def draw_detections(frame, detections: list[Detection], reason: str = ""):
    if cv2 is None or frame is None:
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    # danger zone guide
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

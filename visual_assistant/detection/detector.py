"""YOLO-based object detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise RuntimeError(
        "Ultralytics is required for object detection. Install with `pip install ultralytics`."
    ) from exc


@dataclass(slots=True)
class Detection:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    depth: float | None = None


class DetectionEngine:
    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        device: str | None = None,
        classes: Sequence[str] | None = None,
        conf_threshold: float = 0.35,
    ) -> None:
        self._model = YOLO(model_name)
        if device:
            self._model.to(device)
        self._classes = set(c.lower() for c in classes) if classes else None
        self._conf_threshold = conf_threshold

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self._model(frame, verbose=False)[0]
        detections: List[Detection] = []
        for box in results.boxes:
            conf = float(box.conf.item())
            label_idx = int(box.cls.item())
            label = results.names[label_idx]
            if self._classes and label.lower() not in self._classes:
                continue
            if conf < self._conf_threshold:
                continue
            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = map(int, xyxy)
            detections.append(
                Detection(
                    label=label,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                )
            )
        return detections

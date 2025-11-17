"""Depth estimation via MiDaS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch


@dataclass(slots=True)
class DepthResult:
    map: np.ndarray
    normalized: np.ndarray


class DepthEstimator:
    def __init__(self, model_type: str = "DPT_Hybrid", device: str | None = None) -> None:
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = torch.hub.load("intel-isl/MiDaS", model_type).to(self._device)
        self._model.eval()
        self._transform = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform

    def predict(self, frame: np.ndarray) -> DepthResult:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_batch = self._transform(rgb).to(self._device)
        with torch.no_grad():
            prediction = self._model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        depth_map = prediction.cpu().numpy()
        normalized = cv2.normalize(depth_map, None, 0, 1, cv2.NORM_MINMAX)
        return DepthResult(map=depth_map, normalized=normalized)

    @staticmethod
    def depth_for_bbox(depth_result: DepthResult, bbox: tuple[int, int, int, int]) -> Optional[float]:
        x1, y1, x2, y2 = bbox
        region = depth_result.normalized[y1:y2, x1:x2]
        if region.size == 0:
            return None
        return float(np.median(region))

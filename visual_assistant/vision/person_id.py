"""Face identification utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import cv2
import face_recognition
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PersonHit:
    name: str
    confidence: float
    bbox: tuple[int, int, int, int]


class PersonIdentifier:
    def __init__(self, gallery: Path, tolerance: float = 0.5) -> None:
        self._tolerance = tolerance
        self._encodings: List[np.ndarray] = []
        self._labels: List[str] = []
        self._load_gallery(gallery)

    def _load_gallery(self, gallery: Path) -> None:
        if not gallery.exists():
            raise FileNotFoundError(f"Gallery path does not exist: {gallery}")
        for person_dir in gallery.iterdir():
            if not person_dir.is_dir():
                continue
            label = person_dir.name
            image_iter = (
                list(person_dir.glob("*.jpg"))
                + list(person_dir.glob("*.jpeg"))
                + list(person_dir.glob("*.png"))
            )
            for image_path in image_iter:
                image = face_recognition.load_image_file(str(image_path))
                encodings = face_recognition.face_encodings(image)
                if not encodings:
                    logger.warning("No face encodings found in %s", image_path)
                    continue
                self._encodings.append(encodings[0])
                self._labels.append(label)
        if not self._encodings:
            logger.warning("No valid face encodings found; people identification disabled.")

    def identify(self, frame_bgr: np.ndarray) -> Iterable[PersonHit]:
        if not self._encodings:
            return []
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, known_face_locations=locations)
        hits: list[PersonHit] = []
        for location, encoding in zip(locations, encodings):
            distances = face_recognition.face_distance(self._encodings, encoding)
            if len(distances) == 0:
                continue
            best_idx = int(np.argmin(distances))
            distance = float(distances[best_idx])
            if distance > self._tolerance:
                continue
            name = self._labels[best_idx]
            top, right, bottom, left = location
            hits.append(
                PersonHit(
                    name=name,
                    confidence=max(0.0, 1.0 - distance),
                    bbox=(left, top, right, bottom),
                )
            )
        return hits

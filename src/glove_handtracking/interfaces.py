from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class Preprocessor(Protocol):
    def process(self, frame: np.ndarray) -> Any:
        """Apply image transformations and return a processed frame object."""


class HandDetector(Protocol):
    def detect(self, frame: np.ndarray) -> Any:
        """Return hand bounding boxes or detector-specific results."""


class LandmarkTracker(Protocol):
    def track(self, frame: np.ndarray, boxes: Any | None = None, timestamp_ms: int = 0) -> Any:
        """Return landmarks for a frame, optionally constrained by detector boxes."""


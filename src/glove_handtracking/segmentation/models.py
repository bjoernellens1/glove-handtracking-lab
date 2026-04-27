from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Segment:
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    area: int
    confidence: float
    label: str = "glove"


@dataclass(frozen=True)
class SegmentationResult:
    segments: list[Segment]


@dataclass(frozen=True)
class RoiCrop:
    image: np.ndarray
    masked_image: np.ndarray
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    source_segment: Segment


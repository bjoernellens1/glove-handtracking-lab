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
    # Track lifecycle state for temporal tracking:
    #   observed = confirmed by detector/segmenter this frame
    #   tracked  = propagated by optical flow from previous frame
    #   coasting = optical flow failed, bbox held with decaying confidence
    track_status: str = "observed"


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
    scale: float = 1.0
    pad_x: int = 0
    pad_y: int = 0
    output_size: int = 0
    output_width: int = 0
    output_height: int = 0

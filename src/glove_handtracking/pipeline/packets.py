from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from glove_handtracking.segmentation.models import RoiCrop, SegmentationResult


@dataclass
class PipelineFrame:
    frame_id: int
    timestamp_ms: float
    raw_bgr: np.ndarray
    process_bgr: np.ndarray
    processed_bgr: np.ndarray
    preprocess_mask: np.ndarray | None
    profile: dict[str, Any]


@dataclass
class SegmentationJob:
    frame_id: int
    timestamp_ms: float
    image_bgr: np.ndarray
    output_shape: tuple[int, int]
    scale_x: float = 1.0
    scale_y: float = 1.0
    # Optional ROI: when set, the image_bgr is a crop of the full frame.
    # After segmentation, results are mapped back to full-frame coordinates
    # using roi_offset_x / roi_offset_y.
    roi_offset_x: int = 0
    roi_offset_y: int = 0
    # When ROI feeding is active, masks are first resized to roi_output_shape
    # (crop dimensions), then placed in a full-frame canvas at the offset.
    roi_output_shape: tuple[int, int] | None = None


@dataclass
class SegmentationJobResult:
    frame_id: int
    timestamp_ms: float
    segmentation: SegmentationResult | None
    infer_ms: float
    error: str | None = None


@dataclass
class FrameResult:
    frame: PipelineFrame
    segmentation: SegmentationResult | None = None
    roi_crop: RoiCrop | None = None
    keypoint_result: Any | None = None
    status: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)

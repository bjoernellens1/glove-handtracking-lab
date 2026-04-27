from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from glove_handtracking.segmentation.models import Segment


def colorize_segments(
    image: np.ndarray,
    segments: list[Segment],
    config: dict[str, Any],
) -> np.ndarray:
    """Recolor selected segment pixels without changing the rest of the frame."""
    color_config = config.get("preprocessing", {}).get("segment_colorize", {})
    if not color_config.get("enabled", False) or not segments:
        return image

    mask = _combined_mask(segments, image.shape[:2], int(color_config.get("feather", 3)))
    if mask is None:
        return image

    target_hue = int(color_config.get("target_hue", 18))
    target_sat = int(color_config.get("target_saturation", 80))
    value_percent = float(color_config.get("value_percent", 110))
    value_offset = float(color_config.get("value_offset", 0))
    min_value = int(color_config.get("min_value", 0))
    alpha = np.clip(float(color_config.get("alpha_percent", 75)) / 100.0, 0.0, 1.0)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    recolored_hsv = hsv.copy()
    recolored_hsv[:, :, 0] = np.clip(target_hue, 0, 179)
    recolored_hsv[:, :, 1] = np.clip(target_sat, 0, 255)
    value = hsv[:, :, 2].astype(np.float32) * (value_percent / 100.0) + value_offset
    if min_value > 0:
        value = np.maximum(value, min_value)
    recolored_hsv[:, :, 2] = np.clip(value, 0, 255).astype(np.uint8)
    recolored = cv2.cvtColor(recolored_hsv, cv2.COLOR_HSV2BGR)

    mask_f = (mask.astype(np.float32) / 255.0)[:, :, None] * alpha
    output = image.astype(np.float32) * (1.0 - mask_f) + recolored.astype(np.float32) * mask_f
    return np.clip(output, 0, 255).astype(np.uint8)


def _combined_mask(segments: list[Segment], shape: tuple[int, int], feather: int) -> np.ndarray | None:
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    for segment in segments:
        if segment.mask.shape[:2] != (height, width):
            segment_mask = cv2.resize(segment.mask, (width, height), interpolation=cv2.INTER_NEAREST)
        else:
            segment_mask = segment.mask
        mask = cv2.bitwise_or(mask, np.where(segment_mask > 0, 255, 0).astype(np.uint8))
    if not np.any(mask):
        return None
    if feather > 0:
        kernel_size = feather * 2 + 1
        mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)
    return mask

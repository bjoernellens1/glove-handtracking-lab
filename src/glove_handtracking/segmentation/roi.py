from __future__ import annotations

import cv2
import numpy as np

from glove_handtracking.segmentation.models import RoiCrop, Segment


def extract_roi(
    frame: np.ndarray,
    segment: Segment,
    expand: float,
    output_size: int,
    background: str,
) -> RoiCrop:
    height, width = frame.shape[:2]
    x, y, w, h = _expanded_bbox(segment.bbox, expand, width, height)
    crop = frame[y : y + h, x : x + w]
    mask_crop = segment.mask[y : y + h, x : x + w]
    masked_crop = _apply_background(crop, mask_crop, background)
    scale = 1.0
    if output_size > 0:
        crop, scale = _resize_keep_aspect(crop, output_size)
        masked_crop, _ = _resize_keep_aspect(masked_crop, output_size)
        mask_crop, _ = _resize_keep_aspect(mask_crop, output_size)
    return RoiCrop(
        image=crop,
        masked_image=masked_crop,
        mask=mask_crop,
        bbox=(x, y, w, h),
        source_segment=segment,
        scale=scale,
        pad_x=0,
        pad_y=0,
        output_size=output_size,
        output_width=crop.shape[1],
        output_height=crop.shape[0],
    )


def _expanded_bbox(
    bbox: tuple[int, int, int, int],
    expand: float,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    pad_x = int(w * expand)
    pad_y = int(h * expand)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(frame_width, x + w + pad_x)
    y2 = min(frame_height, y + h + pad_y)
    return x1, y1, max(1, x2 - x1), max(1, y2 - y1)


def _apply_background(crop: np.ndarray, mask: np.ndarray, background: str) -> np.ndarray:
    if background == "keep":
        return crop.copy()
    if background == "white":
        output = np.full_like(crop, 255)
    else:
        output = np.zeros_like(crop)
    return np.where(mask[:, :, None] > 0, crop, output).astype(np.uint8)


def letterbox_square(image: np.ndarray, size: int, fill: int = 0) -> tuple[np.ndarray, float, int, int]:
    height, width = image.shape[:2]
    scale = size / max(height, width)
    resized_width = max(1, int(width * scale))
    resized_height = max(1, int(height * scale))
    interpolation = cv2.INTER_NEAREST if image.ndim == 2 else cv2.INTER_AREA
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=interpolation)
    if image.ndim == 2:
        canvas = np.full((size, size), fill, dtype=image.dtype)
    else:
        canvas = np.full((size, size, image.shape[2]), fill, dtype=image.dtype)
    x = (size - resized_width) // 2
    y = (size - resized_height) // 2
    canvas[y : y + resized_height, x : x + resized_width] = resized
    return canvas, scale, x, y


def map_normalized_landmarks_to_frame(landmarks, roi_crop: RoiCrop) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    roi_x, roi_y, _roi_w, _roi_h = roi_crop.bbox
    width = roi_crop.output_width or roi_crop.image.shape[1]
    height = roi_crop.output_height or roi_crop.image.shape[0]
    scale = roi_crop.scale or 1.0
    for landmark in landmarks:
        crop_x = landmark.x * width
        crop_y = landmark.y * height
        frame_x = roi_x + (crop_x - roi_crop.pad_x) / scale
        frame_y = roi_y + (crop_y - roi_crop.pad_y) / scale
        points.append((frame_x, frame_y))
    return points


def _resize_keep_aspect(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if abs(scale - 1.0) < 1e-9:
        return image, 1.0
    resized = cv2.resize(
        image,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale

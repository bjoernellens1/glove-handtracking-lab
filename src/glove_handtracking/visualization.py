from __future__ import annotations

from typing import Any

import cv2
import numpy as np


_HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


def draw_landmarks(image: np.ndarray, result: Any) -> np.ndarray:
    output = image.copy()
    height, width = output.shape[:2]
    for landmarks in getattr(result, "hand_landmarks", None) or []:
        points = [(int(point.x * width), int(point.y * height)) for point in landmarks]
        for start, end in _HAND_CONNECTIONS:
            if start < len(points) and end < len(points):
                cv2.line(output, points[start], points[end], (255, 180, 0), 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(output, point, 4, (0, 255, 80), -1, cv2.LINE_AA)
    return output


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray | None,
    alpha_percent: int,
    enabled: bool = True,
) -> np.ndarray:
    if mask is None or not enabled:
        return image
    color = np.zeros_like(image)
    color[:, :, 1] = 255
    alpha = max(0, min(alpha_percent, 100)) / 100.0
    masked = np.where(mask[:, :, None] > 0, cv2.addWeighted(image, 1 - alpha, color, alpha, 0), image)
    return masked.astype(np.uint8)


def put_status(image: np.ndarray, lines: list[str]) -> np.ndarray:
    output = image.copy()
    font_scale = max(1.0, min(2.2, image.shape[0] / 540.0))
    line_step = int(36 * font_scale)
    y = line_step
    for line in lines:
        cv2.putText(output, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 5)
        cv2.putText(output, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)
        y += line_step
    return output


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    height = max(left.shape[0], right.shape[0])
    left = _fit_height(left, height)
    right = _fit_height(right, height)
    return np.hstack([left, right])


def fit_width(image: np.ndarray, max_width: int) -> np.ndarray:
    if max_width <= 0 or image.shape[1] <= max_width:
        return image
    scale = max_width / image.shape[1]
    height = max(1, int(image.shape[0] * scale))
    return cv2.resize(image, (max_width, height), interpolation=cv2.INTER_AREA)


def _fit_height(image: np.ndarray, height: int) -> np.ndarray:
    if image.shape[0] == height:
        return image
    scale = height / image.shape[0]
    width = int(image.shape[1] * scale)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

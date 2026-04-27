from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class OpenCvCpuPreprocessor:
    name = "opencv-cpu"

    def process(self, frame: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None]:
        image = self._crop(frame, cfg.get("crop", {}))
        image = self._resize(image, cfg.get("resize", {}))
        mask = self._mask(image, cfg.get("mask", {}))
        image = self._hsv_adjust(image, cfg.get("hsv", {}))
        image = self._contrast_gamma(image, cfg)
        image = self._blur(image, int(cfg.get("blur", 0)))
        image = self._sharpen(image, int(cfg.get("sharpen_percent", 0)))
        if bool(cfg.get("negate", False)):
            image = cv2.bitwise_not(image)
        return image, mask

    @staticmethod
    def _crop(image: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
        if not bool(cfg.get("enabled", False)):
            return image
        height, width = image.shape[:2]
        x = max(0, min(int(cfg.get("x", 0)), width - 1))
        y = max(0, min(int(cfg.get("y", 0)), height - 1))
        w = int(cfg.get("w", 0)) or width - x
        h = int(cfg.get("h", 0)) or height - y
        x2 = max(x + 1, min(x + w, width))
        y2 = max(y + 1, min(y + h, height))
        return image[y:y2, x:x2]

    @staticmethod
    def _resize(image: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
        width = int(cfg.get("width", 0))
        height = int(cfg.get("height", 0))
        if width <= 0 and height <= 0:
            return image
        source_height, source_width = image.shape[:2]
        if width <= 0:
            width = int(source_width * (height / source_height))
        if height <= 0:
            height = int(source_height * (width / source_width))
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _hsv_adjust(image: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + int(cfg.get("hue_shift", 0))) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * float(cfg.get("saturation_percent", 100)) / 100, 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * float(cfg.get("value_percent", 100)) / 100, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    @staticmethod
    def _contrast_gamma(image: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
        contrast = float(cfg.get("contrast_percent", 100)) / 100.0
        adjusted = cv2.convertScaleAbs(image, alpha=contrast, beta=0)
        gamma = max(0.2, min(float(cfg.get("gamma", 1.0)), 3.0))
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(adjusted, table)

    @staticmethod
    def _blur(image: np.ndarray, blur: int) -> np.ndarray:
        if blur <= 0:
            return image
        kernel = blur * 2 + 1
        return cv2.GaussianBlur(image, (kernel, kernel), 0)

    @staticmethod
    def _sharpen(image: np.ndarray, sharpen_percent: int) -> np.ndarray:
        if sharpen_percent <= 0:
            return image
        amount = sharpen_percent / 100.0
        blurred = cv2.GaussianBlur(image, (0, 0), 3)
        return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)

    @staticmethod
    def _mask(image: np.ndarray, cfg: dict[str, Any]) -> np.ndarray | None:
        if not bool(cfg.get("enabled", False)):
            return None
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower = np.array(
            [int(cfg.get("h_min", 0)), int(cfg.get("s_min", 0)), int(cfg.get("v_min", 0))],
            dtype=np.uint8,
        )
        upper = np.array(
            [int(cfg.get("h_max", 179)), int(cfg.get("s_max", 255)), int(cfg.get("v_max", 255))],
            dtype=np.uint8,
        )
        mask = cv2.inRange(hsv, lower, upper)
        open_size = int(cfg.get("morph_open", 0))
        close_size = int(cfg.get("morph_close", 0))
        if open_size > 0:
            kernel = np.ones((open_size * 2 + 1, open_size * 2 + 1), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if close_size > 0:
            kernel = np.ones((close_size * 2 + 1, close_size * 2 + 1), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask


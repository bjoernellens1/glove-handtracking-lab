from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from glove_handtracking.preprocessing.opencv_cpu import OpenCvCpuPreprocessor


class OpenCvOpenClPreprocessor(OpenCvCpuPreprocessor):
    """OpenCV Transparent API backend.

    This is intentionally conservative: supported operations are routed through
    UMat/OpenCL where OpenCV can accelerate them, while NumPy-heavy HSV/gamma
    operations fall back to the CPU implementation. The output remains a NumPy
    array because MediaPipe Tasks expects host memory.
    """

    name = "opencv-opencl"

    def __init__(self) -> None:
        cv2.ocl.setUseOpenCL(True)

    def process(self, frame: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None]:
        image = self._crop(frame, cfg.get("crop", {}))
        image = self._resize_opencl(image, cfg.get("resize", {}))
        mask = self._mask(image, cfg.get("mask", {}))
        image = self._hsv_adjust(image, cfg.get("hsv", {}))
        image = self._contrast_gamma(image, cfg)
        image = self._blur_opencl(image, int(cfg.get("blur", 0)))
        image = self._sharpen_opencl(image, int(cfg.get("sharpen_percent", 0)))
        if bool(cfg.get("negate", False)):
            image = cv2.bitwise_not(cv2.UMat(image)).get()
        return image, mask

    def _resize_opencl(self, image: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
        width = int(cfg.get("width", 0))
        height = int(cfg.get("height", 0))
        if width <= 0 and height <= 0:
            return image
        source_height, source_width = image.shape[:2]
        if width <= 0:
            width = int(source_width * (height / source_height))
        if height <= 0:
            height = int(source_height * (width / source_width))
        return cv2.resize(cv2.UMat(image), (width, height), interpolation=cv2.INTER_AREA).get()

    @staticmethod
    def _blur_opencl(image: np.ndarray, blur: int) -> np.ndarray:
        if blur <= 0:
            return image
        kernel = blur * 2 + 1
        return cv2.GaussianBlur(cv2.UMat(image), (kernel, kernel), 0).get()

    @staticmethod
    def _sharpen_opencl(image: np.ndarray, sharpen_percent: int) -> np.ndarray:
        if sharpen_percent <= 0:
            return image
        amount = sharpen_percent / 100.0
        source = cv2.UMat(image)
        blurred = cv2.GaussianBlur(source, (0, 0), 3)
        return cv2.addWeighted(source, 1.0 + amount, blurred, -amount, 0).get()


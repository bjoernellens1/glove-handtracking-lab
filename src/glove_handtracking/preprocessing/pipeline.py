from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from glove_handtracking.preprocessing.opencv_cpu import OpenCvCpuPreprocessor
from glove_handtracking.preprocessing.opencv_opencl import OpenCvOpenClPreprocessor


@dataclass
class ProcessedFrame:
    image: np.ndarray
    mask: np.ndarray | None
    profile: dict[str, Any]


class PreprocessingPipeline:
    def __init__(self, profile: dict[str, Any], backend: str = "opencv-cpu") -> None:
        self.profile = profile
        self.backend_name = backend
        if backend == "opencv-cpu":
            self.backend = OpenCvCpuPreprocessor()
        elif backend == "opencv-opencl":
            self.backend = OpenCvOpenClPreprocessor()
        else:
            raise ValueError(f"Unknown preprocessing backend: {backend}")

    def apply(self, frame: np.ndarray) -> ProcessedFrame:
        cfg = self.profile.get("preprocessing", self.profile)
        image, mask = self.backend.process(frame, cfg)
        return ProcessedFrame(image=image, mask=mask, profile=cfg)


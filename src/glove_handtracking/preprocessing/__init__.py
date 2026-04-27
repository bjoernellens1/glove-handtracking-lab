from __future__ import annotations

from glove_handtracking.preprocessing.opencv_cpu import OpenCvCpuPreprocessor
from glove_handtracking.preprocessing.pipeline import ProcessedFrame, PreprocessingPipeline

__all__ = ["OpenCvCpuPreprocessor", "ProcessedFrame", "PreprocessingPipeline", "create_preprocessor"]


def create_preprocessor(profile: dict, backend: str = "opencv-cpu") -> PreprocessingPipeline:
    if backend == "opencv-cpu":
        return PreprocessingPipeline(profile=profile, backend="opencv-cpu")
    if backend == "opencv-opencl":
        return PreprocessingPipeline(profile=profile, backend="opencv-opencl")
    raise ValueError(f"Unknown preprocessing backend: {backend}")


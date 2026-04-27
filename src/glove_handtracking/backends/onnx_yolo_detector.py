from __future__ import annotations


class OnnxYoloDetector:
    """Placeholder for ONNX Runtime hand/glove detector backend."""

    name = "onnx-yolo"

    def __init__(self, model_path: str, providers: list[str] | None = None) -> None:
        raise NotImplementedError(
            "ONNX detector backend is scaffolded but not implemented yet. "
            "Install onnxruntime and provide a detector model before enabling this backend."
        )


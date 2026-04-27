from __future__ import annotations


class OnnxMmposeLandmarkTracker:
    """Placeholder for ONNX Runtime keypoint/landmark backend."""

    name = "onnx-mmpose"

    def __init__(self, model_path: str, providers: list[str] | None = None) -> None:
        raise NotImplementedError(
            "ONNX landmark backend is scaffolded but not implemented yet. "
            "Export a keypoint model to ONNX before enabling this backend."
        )


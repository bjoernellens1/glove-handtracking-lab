from __future__ import annotations

import os


def configure_runtime_environment() -> None:
    """Set pragmatic defaults before OpenCV/MediaPipe initialize."""

    # The opencv-python Qt bundle in this environment has no Wayland plugin.
    # Prefer xcb immediately instead of probing Wayland and printing warnings.
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts")

    # Reduce TensorFlow Lite / MediaPipe native log noise where respected.
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("GLOG_v", "-1")
    os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "0")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")

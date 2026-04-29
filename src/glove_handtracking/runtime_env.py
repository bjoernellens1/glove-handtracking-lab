from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def configure_runtime_environment() -> None:
    """Set pragmatic defaults before OpenCV/MediaPipe initialize.

    ROCm/HIP-aware configuration:
    - MediaPipe GPU backend (OpenCL) is DISABLED by default because it
      competes with HIP/PyTorch for GPU resources on AMD systems and
      causes HSA runtime crashes.  Set ``MEDIAPIPE_DISABLE_GPU=0`` to
      re-enable if you do not use a torch GPU segmenter.
    - MIOpen / HIP environment variables stabilise kernel compilation
      and reduce runtime variability on gfx1100+ hardware.
    """

    # The opencv-python Qt bundle in this environment has no Wayland plugin.
    # Prefer xcb immediately instead of probing Wayland and printing warnings.
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts")

    # Reduce TensorFlow Lite / MediaPipe native log noise where respected.
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("GLOG_v", "-1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")

    # ── Stability-critical overrides ─────────────────────────────────────
    # These are force-set (not setdefault) because old defaults or user
    # environments may contain values that cause HSA/ROCm crashes.
    _force_env("MEDIAPIPE_DISABLE_GPU", "1")
    _force_env("HSA_ENABLE_SDMA", "0")
    _force_env("MIOPEN_FIND_MODE", "1")
    _force_env("MIOPEN_FIND_ENFORCE", "SEARCH")
    os.environ.setdefault("MIOPEN_ENABLE_LOGGING", "0")
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")


def _force_env(key: str, value: str) -> None:
    """Set ``key=value`` unconditionally, logging if we override an existing value."""
    old = os.environ.get(key)
    if old is not None and old != value:
        log.warning("Overriding %s from %r to %r for ROCm stability", key, old, value)
    os.environ[key] = value

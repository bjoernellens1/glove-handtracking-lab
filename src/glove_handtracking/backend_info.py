from __future__ import annotations

# ruff: noqa: E402

from glove_handtracking.runtime_env import configure_runtime_environment

configure_runtime_environment()

import cv2


def main() -> None:
    print("Backend capability report")
    print(f"OpenCV version: {cv2.__version__}")
    print(f"OpenCL available: {cv2.ocl.haveOpenCL()}")
    cv2.ocl.setUseOpenCL(True)
    print(f"OpenCL enabled: {cv2.ocl.useOpenCL()}")
    try:
        print(f"OpenCL default device: {cv2.ocl.Device.getDefault().name()}")
    except Exception as exc:
        print(f"OpenCL default device: unavailable ({exc})")
    print("MediaPipe backend: CPU baseline via Python Tasks/XNNPACK")
    print("ONNX Runtime backends: scaffolded, not installed/enabled yet")
    try:
        import torch

        print(f"PyTorch: {torch.__version__}")
        print(f"PyTorch HIP: {torch.version.hip}")
        print(f"PyTorch ROCm device available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"PyTorch device 0: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"PyTorch ROCm: unavailable ({exc})")


if __name__ == "__main__":
    main()

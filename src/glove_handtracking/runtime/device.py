from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TorchRuntimeInfo:
    available: bool
    torch_version: str | None = None
    hip_version: str | None = None
    cuda_available: bool = False
    device_name: str | None = None
    gcn_arch: str | None = None
    error: str | None = None


def configure_repo_rocm_cache(repo_root: Path) -> dict[str, str]:
    cache_root = repo_root / ".cache"
    values = {
        "MIOPEN_USER_DB_PATH": str(cache_root / "miopen"),
        "MIOPEN_CUSTOM_CACHE_DIR": str(cache_root / "miopen"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "torchinductor"),
    }
    for key, value in values.items():
        os.environ.setdefault(key, value)
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    return {key: os.environ[key] for key in values}


def torch_runtime_info() -> TorchRuntimeInfo:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on optional runtime
        return TorchRuntimeInfo(available=False, error=str(exc))

    cuda_available = bool(torch.cuda.is_available())
    device_name = None
    gcn_arch = None
    if cuda_available:
        try:
            device_name = torch.cuda.get_device_name(0)
            props: Any = torch.cuda.get_device_properties(0)
            gcn_arch = getattr(props, "gcnArchName", None)
        except Exception as exc:  # pragma: no cover - depends on GPU runtime
            device_name = f"unavailable: {exc}"
    return TorchRuntimeInfo(
        available=True,
        torch_version=str(torch.__version__),
        hip_version=str(getattr(torch.version, "hip", None)),
        cuda_available=cuda_available,
        device_name=device_name,
        gcn_arch=gcn_arch,
    )


def normalize_torch_device(requested: str) -> str:
    if requested == "rocm":
        return "cuda"
    if requested != "auto":
        return requested
    info = torch_runtime_info()
    return "cuda" if info.cuda_available else "cpu"


def dtype_label(requested: str, device: str) -> str:
    if requested != "auto":
        return requested
    return "bf16" if device == "cuda" else "fp32"


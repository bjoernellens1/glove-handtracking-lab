from __future__ import annotations

from typing import Any

from glove_handtracking.segmentation.hsv_segmenter import HsvGloveSegmenter
from glove_handtracking.segmentation.efficientsam3_segmenter import EfficientSam3Segmenter
from glove_handtracking.segmentation.transformers_segmenter import Sam3ImageSegmenter
from glove_handtracking.segmentation.sam3_video_segmenter import Sam3VideoSegmenter


def create_segmenter(
    name: str,
    config: dict[str, Any],
    min_area: int,
    prompts: list[str],
    sam_model: str | None,
    provider_names: list[str],
    torch_device: str = "auto",
    torch_dtype: str = "auto",
    cache_text_embeds: bool = False,
    fallback_to_cpu: bool = False,
    top_k: int = 3,
) -> Any:
    if name == "none":
        return None
    if name == "hsv-glove":
        return HsvGloveSegmenter(config=config, min_area=min_area)

    # sam3 / sam3-video → facebook/sam3 (video model, stateful tracking)
    if name in ("sam3", "sam3-video"):
        repo_id = "facebook/sam3"
        return Sam3VideoSegmenter(
            model_path=sam_model or _repo_default_model_dir(repo_id),
            prompts=prompts,
            device=_resolve_torch_device(torch_device, provider_names),
            torch_dtype=torch_dtype,
            min_area=min_area,
            max_masks=top_k,
        )

    # sam3-image / sam3-lite-text-l → transformers image-style segmenters
    if name in ("sam3-lite-text-l", "sam3-image"):
        repo_id = "yonigozlan/sam3-litetext-l"
        return Sam3ImageSegmenter(
            model_path=sam_model or _repo_default_model_dir(repo_id),
            prompts=prompts,
            device=_resolve_torch_device(torch_device, provider_names),
            min_area=min_area,
            cache_text_embeds=cache_text_embeds,
        )

    # efficientsam3 → local sam3 package (separate ROCm-aware implementation)
    if name == "efficientsam3":
        repo_id = "Simon7108528/EfficientSAM3"
        return EfficientSam3Segmenter(
            model_path=sam_model or _repo_default_model_dir(repo_id),
            prompts=prompts,
            device=_resolve_torch_device(torch_device, provider_names),
            min_area=min_area,
            fallback_to_cpu=fallback_to_cpu,
        )

    raise ValueError(f"Unknown segmenter: {name}")


def _resolve_torch_device(torch_device: str, provider_names: list[str]) -> str:
    if torch_device != "auto":
        return torch_device
    if "rocm" in provider_names or "migraphx" in provider_names:
        return "rocm"
    return "auto"


def _repo_default_model_dir(repo_id: str) -> str:
    from pathlib import Path

    return str(Path("models/hf") / repo_id.replace("/", "_"))

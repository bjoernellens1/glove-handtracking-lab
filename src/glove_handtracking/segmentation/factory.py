from __future__ import annotations

from typing import Any

from glove_handtracking.segmentation.hsv_segmenter import HsvGloveSegmenter
from glove_handtracking.segmentation.efficientsam3_segmenter import EfficientSam3Segmenter
from glove_handtracking.segmentation.transformers_segmenter import (
    TransformersPromptSegmenter,
    repo_default_model_dir,
)


def create_segmenter(
    name: str,
    config: dict[str, Any],
    min_area: int,
    prompts: list[str],
    sam_model: str | None,
    provider_names: list[str],
    torch_device: str = "auto",
    cache_text_embeds: bool = False,
    fallback_to_cpu: bool = False,
):
    if name == "none":
        return None
    if name == "hsv-glove":
        return HsvGloveSegmenter(config=config, min_area=min_area)
    if name in ("sam3", "sam3-lite-text-l"):
        repo_id = {
            "sam3": "facebook/sam3",
            "sam3-lite-text-l": "yonigozlan/sam3-litetext-l",
        }[name]
        return TransformersPromptSegmenter(
            model_path=sam_model or repo_default_model_dir(repo_id),
            prompts=prompts,
            device=_resolve_torch_device(torch_device, provider_names),
            min_area=min_area,
            cache_text_embeds=cache_text_embeds,
        )
    if name == "efficientsam3":
        repo_id = "Simon7108528/EfficientSAM3"
        return EfficientSam3Segmenter(
            model_path=sam_model or repo_default_model_dir(repo_id),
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

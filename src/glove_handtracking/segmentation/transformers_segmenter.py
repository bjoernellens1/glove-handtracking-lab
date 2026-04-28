from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from glove_handtracking.segmentation.models import Segment, SegmentationResult


class Sam3ImageSegmenter:
    """
    Image-style SAM3 segmenter using Sam3ForMediaForegroundSegmentation.

    This is a **stateless** segmenter: each call to ``segment()`` produces
    masks for a single image given text prompts. There is no video memory,
    temporal propagation, or tracking state.

    This is the correct backend for:
    - single-frame debugging
    - initial object discovery / bootstrapping
    - periodic re-detection to repair a video tracker's state
    - benchmark comparison

    It is NOT suitable as the primary live-video tracker — use
    ``Sam3VideoSegmenter`` for that.

    Raises ``RuntimeError`` if loaded with a video-model checkpoint
    (``model_type == "sam3_video"``), which must be used with
    ``Sam3VideoSegmenter`` instead.
    """

    name = "sam3-image"

    def __init__(
        self,
        model_path: str,
        prompts: list[str],
        device: str = "auto",
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
        min_area: int = 700,
        cache_text_embeds: bool = False,
    ) -> None:
        if not model_path:
            raise ValueError("model_path is required")
        self.model_path = model_path
        self.prompts = prompts or ["blue glove", "black glove", "gloved hand"]
        self.threshold = threshold
        self.mask_threshold = mask_threshold
        self.min_area = min_area
        self.cache_text_embeds = cache_text_embeds

        import torch  # noqa: PLC0415
        from transformers import AutoConfig, AutoModel, AutoProcessor  # noqa: PLC0415

        self.torch = torch
        self.device = self._resolve_device(device)
        self.model_config = AutoConfig.from_pretrained(model_path)
        self._reject_unsupported_model_config()
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(self.device)
        self.model.eval()
        self._text_embeds_by_prompt = self._precompute_text_embeds() if cache_text_embeds else {}
        if cache_text_embeds and not self._text_embeds_by_prompt:
            print("WARNING: text embedding cache requested but not active for this model.")

    def segment(self, frame: np.ndarray) -> SegmentationResult:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        all_segments: list[Segment] = []
        for prompt in self.prompts:
            all_segments.extend(self._segment_prompt(image, frame.shape[:2], prompt))
        all_segments.sort(key=lambda segment: (segment.confidence, segment.area), reverse=True)
        return SegmentationResult(segments=all_segments)

    def _segment_prompt(
        self,
        image: Image.Image,
        image_shape: tuple[int, int],
        prompt: str,
    ) -> list[Segment]:
        text_embeds = self._text_embeds_by_prompt.get(prompt)
        image_inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            if text_embeds is not None:
                outputs = self.model(pixel_values=image_inputs["pixel_values"], text_embeds=text_embeds)
            else:
                if not hasattr(self.processor, "tokenizer"):
                    raise RuntimeError("Selected SAM3 processor does not expose a tokenizer.")
                text_inputs = self.processor.tokenizer(prompt, return_tensors="pt").to(self.device)
                outputs = self.model(
                    pixel_values=image_inputs["pixel_values"],
                    input_ids=text_inputs["input_ids"],
                    attention_mask=text_inputs.get("attention_mask"),
                )

        post = self._post_process(outputs, image_inputs, image_shape)
        masks = post.get("masks", [])
        boxes = post.get("boxes", [])
        scores = post.get("scores", [])
        segments: list[Segment] = []
        for index, mask in enumerate(masks):
            mask_np = self._to_mask(mask, image_shape)
            area = int(mask_np.sum() // 255)
            if area < self.min_area:
                continue
            bbox = self._bbox(mask_np, boxes[index] if index < len(boxes) else None)
            score = float(scores[index].detach().cpu().item()) if index < len(scores) else 1.0
            segments.append(
                Segment(
                    mask=mask_np,
                    bbox=bbox,
                    area=area,
                    confidence=score,
                    label=prompt,
                )
            )
        return segments

    def _post_process(self, outputs, inputs, image_shape: tuple[int, int]) -> dict[str, Any]:
        processor = self.processor
        if hasattr(processor, "post_process_instance_segmentation"):
            return processor.post_process_instance_segmentation(
                outputs,
                threshold=self.threshold,
                mask_threshold=self.mask_threshold,
                target_sizes=inputs.get("original_sizes").tolist(),
            )[0]
        if hasattr(processor, "post_process_panoptic_segmentation"):
            return processor.post_process_panoptic_segmentation(
                outputs,
                threshold=self.threshold,
                mask_threshold=self.mask_threshold,
                target_sizes=inputs.get("original_sizes").tolist(),
            )[0]
        raise NotImplementedError(
            "The selected Transformers processor does not provide a supported SAM3 post-process method."
        )

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            return "cuda" if self.torch.cuda.is_available() else "cpu"
        if device == "rocm":
            if not self.torch.cuda.is_available():
                raise RuntimeError("Requested ROCm, but torch.cuda.is_available() is false.")
            return "cuda"
        return device

    def _precompute_text_embeds(self) -> dict[str, Any]:
        if not hasattr(self.model, "get_text_features") or not hasattr(self.processor, "tokenizer"):
            return {}
        text_embeds_by_prompt = {}
        for prompt in self.prompts:
            tokens = self.processor.tokenizer(prompt, return_tensors="pt").to(self.device)
            try:
                with self.torch.inference_mode():
                    text_outputs = self.model.get_text_features(
                        input_ids=tokens["input_ids"],
                        attention_mask=tokens.get("attention_mask"),
                    )
            except Exception as exc:
                print(f"Disabling text embedding cache after {exc.__class__.__name__}: {exc}")
                return {}
            text_embeds_by_prompt[prompt] = text_outputs.pooler_output
        return text_embeds_by_prompt

    def _reject_unsupported_model_config(self) -> None:
        model_type = getattr(self.model_config, "model_type", "")
        architecture_names = set(getattr(self.model_config, "architectures", []) or [])
        if model_type == "sam3_video" or "Sam3VideoModel" in architecture_names:
            raise RuntimeError(
                "The configured SAM3 checkpoint is a video model and requires a "
                "stateful inference_session. The current segmenter supports image-style "
                "text-prompt models only. Use --segmenter sam3-video for the video path, "
                "or use --segmenter sam3-image for the image-style fallback/repair path."
            )

    @staticmethod
    def _to_mask(mask, image_shape: tuple[int, int]) -> np.ndarray:
        if hasattr(mask, "detach"):
            mask_np = mask.detach().cpu().numpy()
        else:
            mask_np = np.asarray(mask)
        if mask_np.dtype != np.bool_:
            mask_np = mask_np > 0
        mask_np = (mask_np.astype(np.uint8) * 255)
        if mask_np.shape[:2] != image_shape:
            mask_np = cv2.resize(mask_np, (image_shape[1], image_shape[0]), interpolation=cv2.INTER_NEAREST)
        return mask_np

    @staticmethod
    def _bbox(mask: np.ndarray, box) -> tuple[int, int, int, int]:
        if box is not None:
            if hasattr(box, "detach"):
                values = box.detach().cpu().numpy().astype(int).tolist()
            else:
                values = np.asarray(box).astype(int).tolist()
            x1, y1, x2, y2 = values[:4]
            return x1, y1, max(1, x2 - x1), max(1, y2 - y1)
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return 0, 0, 1, 1
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        return x1, y1, max(1, x2 - x1 + 1), max(1, y2 - y1 + 1)


def repo_default_model_dir(repo_id: str) -> str:
    repo_name = repo_id.replace("/", "_")
    return str(Path("models/hf") / repo_name)

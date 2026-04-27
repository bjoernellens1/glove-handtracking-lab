from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import cv2
import numpy as np
from PIL import Image

from glove_handtracking.segmentation.models import Segment, SegmentationResult


class EfficientSam3Segmenter:
    name = "efficientsam3"

    def __init__(
        self,
        model_path: str,
        prompts: list[str],
        device: str = "auto",
        text_encoder_type: str = "MobileCLIP-S0",
        text_encoder_context_length: int = 16,
        confidence_threshold: float = 0.1,
        min_area: int = 700,
        fallback_to_cpu: bool = True,
    ) -> None:
        if not model_path:
            raise ValueError("model_path is required")
        self.model_path = Path(model_path)
        self.prompts = prompts or ["blue glove", "black glove", "gloved hand"]
        self.text_encoder_type = text_encoder_type
        self.text_encoder_context_length = text_encoder_context_length
        self.confidence_threshold = confidence_threshold
        self.min_area = min_area
        self.fallback_to_cpu = fallback_to_cpu
        self._preferred_device = device
        self._resolved_device = None
        self._load_model(device)

    def segment(self, frame: np.ndarray) -> SegmentationResult:
        try:
            return self._segment_impl(frame)
        except RuntimeError as exc:
            if self.fallback_to_cpu and self._should_fallback_to_cpu(exc):
                warnings.warn(
                    "EfficientSAM3 ROCm inference failed on this runtime; falling back to CPU.",
                    RuntimeWarning,
                )
                self._load_model("cpu")
                return self._segment_impl(frame)
            raise

    def _segment_impl(self, frame: np.ndarray) -> SegmentationResult:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        state = self.processor.set_image(image)
        all_segments: list[Segment] = []
        for prompt in self.prompts:
            if hasattr(self.processor, "reset_all_prompts"):
                self.processor.reset_all_prompts(state)
            state = self.processor.set_text_prompt(state=state, prompt=prompt)
            all_segments.extend(self._segments_from_state(state, prompt))
        all_segments.sort(key=lambda segment: (segment.confidence, segment.area), reverse=True)
        return SegmentationResult(segments=all_segments)

    def _load_model(self, device: str) -> None:
        import torch  # noqa: PLC0415
        from sam3.model.sam3_image_processor import Sam3Processor  # noqa: PLC0415
        from sam3.model_builder import build_sam3_image_model  # noqa: PLC0415
        import sam3 as sam3_pkg  # noqa: PLC0415

        resolved_device = self._resolve_device(device, torch)
        checkpoint_path = self._resolve_checkpoint_path()
        bpe_path = Path(sam3_pkg.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        if not bpe_path.exists():
            raise FileNotFoundError(f"SAM3 BPE vocabulary not found: {bpe_path}")

        self.model = build_sam3_image_model(
            bpe_path=str(bpe_path),
            checkpoint_path=str(checkpoint_path),
            load_from_HF=False,
            enable_segmentation=True,
            enable_inst_interactivity=False,
            compile=False,
            text_encoder_type=self.text_encoder_type,
            text_encoder_context_length=self.text_encoder_context_length,
            device=resolved_device,
        )
        self.model.to(resolved_device)
        self.model.eval()
        self.processor = Sam3Processor(
            self.model,
            device=resolved_device,
            confidence_threshold=self.confidence_threshold,
        )
        self.torch = torch
        self._resolved_device = resolved_device

    def _resolve_checkpoint_path(self) -> Path:
        if self.model_path.is_file():
            return self.model_path

        candidates = [
            self.model_path / "stage1_all_converted" / "efficient_sam3_tinyvit_s.pt",
            self.model_path / "stage1_all_converted" / "efficient_sam3_tinyvit_l.pt",
            self.model_path / "stage1_all_converted" / "efficient_sam3_efficientvit_s.pt",
            self.model_path / "stage1_all_converted" / "efficient_sam3_tinyvit_m.pt",
            self.model_path / "stage1_all_converted" / "efficient_sam3_efficientvit_m.pt",
            self.model_path / "stage1_all_converted" / "efficient_sam3_efficientvit_l.pt",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            f"Could not find an EfficientSAM3 checkpoint under {self.model_path}. "
            "Expected one of the staged weight files in stage1_all_converted/."
        )

    @staticmethod
    def _resolve_device(device: str, torch_module: Any):
        if device == "auto":
            return torch_module.device("cuda" if torch_module.cuda.is_available() else "cpu")
        if device in {"rocm", "cuda"}:
            return torch_module.device("cuda" if torch_module.cuda.is_available() else "cpu")
        return torch_module.device(device)

    @staticmethod
    def _should_fallback_to_cpu(exc: RuntimeError) -> bool:
        message = str(exc).lower()
        return "miopen" in message or "hiprtc" in message or "hip" in message

    def _segments_from_state(self, state: dict[str, Any], prompt: str) -> list[Segment]:
        masks = state.get("masks", [])
        boxes = state.get("boxes", [])
        scores = state.get("scores", [])
        segments: list[Segment] = []
        for index, mask in enumerate(masks):
            mask_np = EfficientSam3Segmenter._to_mask(mask)
            area = int(mask_np.sum() // 255)
            if area <= 0:
                continue
            bbox = EfficientSam3Segmenter._bbox(mask_np, boxes[index] if index < len(boxes) else None)
            score = float(scores[index].detach().cpu().item()) if index < len(scores) and hasattr(scores[index], "detach") else float(scores[index]) if index < len(scores) else 1.0
            if area < self.min_area:
                continue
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

    @staticmethod
    def _to_mask(mask) -> np.ndarray:
        if hasattr(mask, "detach"):
            mask_np = mask.detach().cpu().numpy()
        else:
            mask_np = np.asarray(mask)
        if mask_np.dtype != np.bool_:
            mask_np = mask_np > 0
        return mask_np.astype(np.uint8) * 255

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

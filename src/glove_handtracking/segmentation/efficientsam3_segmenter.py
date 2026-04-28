from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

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
        self._ensure_local_sam3_checkout()
        import torch  # noqa: PLC0415
        from sam3.model.sam3_image_processor import Sam3Processor  # noqa: PLC0415
        from sam3.model_builder import build_efficientsam3_image_model  # noqa: PLC0415
        import sam3 as sam3_pkg  # noqa: PLC0415

        resolved_device = self._resolve_device(device, torch)
        checkpoint_path = self._resolve_checkpoint_path()
        model_spec = self._model_spec_from_checkpoint(checkpoint_path)
        bpe_path = Path(sam3_pkg.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        if not bpe_path.exists():
            raise FileNotFoundError(f"SAM3 BPE vocabulary not found: {bpe_path}")

        self.model = build_efficientsam3_image_model(
            bpe_path=str(bpe_path),
            checkpoint_path=str(checkpoint_path),
            load_from_HF=False,
            enable_segmentation=True,
            enable_inst_interactivity=False,
            compile=False,
            backbone_type=model_spec["backbone_type"],
            model_name=model_spec["model_name"],
            text_encoder_type=model_spec["text_encoder_type"],
            text_encoder_context_length=model_spec["text_encoder_context_length"],
            text_encoder_pos_embed_table_size=model_spec["text_encoder_context_length"],
            interpolate_pos_embed=False,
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

    @staticmethod
    def _ensure_local_sam3_checkout() -> None:
        try:
            import sam3  # noqa: PLC0415
            _ = sam3  # keep local import to satisfy linters when already installed
            return
        except ModuleNotFoundError:
            pass

        repo_root = Path(__file__).resolve().parents[3]
        candidates = [
            repo_root / "external" / "efficientsam3",
            repo_root / "external" / "efficientsam3" / "sam3",
        ]
        for candidate in candidates:
            if candidate.exists() and str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate.parent if candidate.name == "sam3" else candidate))
        try:
            import sam3  # noqa: PLC0415
            _ = sam3
        except ModuleNotFoundError as exc:
            if exc.name != "sam3":
                raise ModuleNotFoundError(
                    f"Could import local 'sam3', but dependency '{exc.name}' is missing. "
                    "Run scripts/setup_efficientsam3_code.sh."
                ) from exc
            raise ModuleNotFoundError(
                "Could not import 'sam3'. Run scripts/setup_efficientsam3_code.sh or keep the "
                "repo-local external/efficientsam3 checkout in place."
            ) from exc

    def _resolve_checkpoint_path(self) -> Path:
        if self.model_path.is_file():
            return self.model_path

        candidates = [
            self.model_path / "stage1_all_converted" / "efficient_sam3_tinyvit_11m_mobileclip_s1.pth",
            self.model_path / "stage1_all_converted" / "efficient_sam3_tinyvit_5m_mobileclip_s1.pth",
            self.model_path / "stage1_all_converted" / "efficient_sam3_efficientvit-b0_mobileclip_s1.pth",
            self.model_path / "stage1_all_converted" / "efficient_sam3_efficientvit-b1_mobileclip_s1.pth",
            self.model_path / "stage1_all_converted" / "efficient_sam3_repvit-m0_9_mobileclip_s1.pth",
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

    def _model_spec_from_checkpoint(self, checkpoint_path: Path) -> dict[str, Any]:
        name = checkpoint_path.name
        if "ctx16" in name:
            context_length = 16
        elif "ctx32" in name:
            context_length = 32
        elif "stage1_all_converted" in checkpoint_path.parts:
            context_length = 77
        else:
            context_length = self.text_encoder_context_length
        text_encoder = self.text_encoder_type
        if "mobileclip_s1" in name:
            text_encoder = "MobileCLIP-S1"
        elif "mobileclip_s0" in name:
            text_encoder = "MobileCLIP-S0"
        elif "mobileclip2_l" in name:
            text_encoder = "MobileCLIP2-L"

        if "tinyvit_5m" in name or "tinyvit_s" in name:
            return {
                "backbone_type": "tinyvit",
                "model_name": "5m",
                "text_encoder_type": text_encoder,
                "text_encoder_context_length": context_length,
            }
        if "tinyvit_21m" in name or "tinyvit_l" in name:
            return {
                "backbone_type": "tinyvit",
                "model_name": "21m",
                "text_encoder_type": text_encoder,
                "text_encoder_context_length": context_length,
            }
        if "tinyvit_11m" in name or "tinyvit_m" in name or "tiny_vit_11m" in name:
            return {
                "backbone_type": "tinyvit",
                "model_name": "11m",
                "text_encoder_type": text_encoder,
                "text_encoder_context_length": context_length,
            }
        if "efficientvit-b0" in name or "efficientvit_s" in name:
            return {
                "backbone_type": "efficientvit",
                "model_name": "b0",
                "text_encoder_type": text_encoder,
                "text_encoder_context_length": context_length,
            }
        if "efficientvit-b1" in name or "efficientvit_m" in name:
            return {
                "backbone_type": "efficientvit",
                "model_name": "b1",
                "text_encoder_type": text_encoder,
                "text_encoder_context_length": context_length,
            }
        if "efficientvit-b2" in name or "efficientvit_l" in name:
            return {
                "backbone_type": "efficientvit",
                "model_name": "b2",
                "text_encoder_type": text_encoder,
                "text_encoder_context_length": context_length,
            }
        if "repvit-m0_9" in name or "repvit_s" in name:
            return {
                "backbone_type": "repvit",
                "model_name": "m0.9",
                "text_encoder_type": text_encoder,
                "text_encoder_context_length": context_length,
            }
        if "repvit-m1_1" in name or "repvit_m" in name:
            return {
                "backbone_type": "repvit",
                "model_name": "m1.1",
                "text_encoder_type": text_encoder,
                "text_encoder_context_length": context_length,
            }
        if "repvit-m2_3" in name or "repvit_l" in name:
            return {
                "backbone_type": "repvit",
                "model_name": "m2.3",
                "text_encoder_type": text_encoder,
                "text_encoder_context_length": context_length,
            }
        raise ValueError(f"Could not infer EfficientSAM3 model spec from checkpoint: {checkpoint_path}")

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
            score = self._score_at(scores, index)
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
    def _score_at(scores, index: int) -> float:
        if index >= len(scores):
            return 1.0
        score = scores[index]
        if hasattr(score, "detach"):
            return float(score.detach().cpu().item())
        return float(score)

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

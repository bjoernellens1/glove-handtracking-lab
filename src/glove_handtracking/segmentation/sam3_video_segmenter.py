from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from glove_handtracking.segmentation.models import Segment, SegmentationResult


class Sam3VideoSegmenter:
    """
    Stateful video-segmenter backend using Sam3VideoModel.

    This is the primary tracker for glove tracking: it owns an inference
    session with video memory and propagates object masks across frames.
    Use ``initialize()`` on the first keyframe, then ``step()`` on each
    subsequent frame. Use ``repair()`` to re-initialize after tracking loss.

    The underlying model is ``Sam3VideoModel`` with ``Sam3VideoProcessor``
    from transformers. It accepts text prompts and automatically tracks all
    objects matching the concept.
    """

    name = "sam3-video"

    def __init__(
        self,
        model_path: str,
        prompts: list[str],
        device: str = "auto",
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
        min_area: int = 700,
    ) -> None:
        if not model_path:
            raise ValueError("model_path is required")
        self.model_path = model_path
        self.prompts = prompts or ["blue glove", "black glove", "gloved hand"]
        self.threshold = threshold
        self.mask_threshold = mask_threshold
        self.min_area = min_area

        import torch  # noqa: PLC0415

        self._torch = torch
        self._device = self._resolve_device(device)

        from transformers import Sam3VideoModel, Sam3VideoProcessor  # noqa: PLC0415

        self._model = Sam3VideoModel.from_pretrained(model_path).to(self._device)
        self._model.eval()
        self._processor = Sam3VideoProcessor.from_pretrained(model_path)

        self._session: Any | None = None
        self._frame_idx = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def initialize(self, frame: np.ndarray, prompts: list[str] | None = None) -> SegmentationResult:
        """
        Initialize video tracking on the first keyframe.

        Creates a fresh inference session, adds one or more text prompts,
        and returns initial segmentation masks.
        """
        self._frame_idx = 0
        self._session = self._processor.init_video_session(
            inference_device=self._device,
            dtype=self._torch.float32,
        )
        for prompt in (prompts or self.prompts):
            self._session = self._processor.add_text_prompt(
                inference_session=self._session,
                text=prompt,
            )
        return self._segment_frame(frame)

    def step(self, frame: np.ndarray) -> SegmentationResult:
        """
        Propagate masks on the next frame using the stored inference session.

        Raises ``RuntimeError`` if the session has not been initialized.
        """
        if self._session is None:
            raise RuntimeError(
                "Video session not initialized. Call ``initialize()`` on the "
                "first frame before calling ``step()``."
            )
        self._frame_idx += 1
        return self._segment_frame(frame)

    def repair(self, frame: np.ndarray, prompts: list[str] | None = None) -> SegmentationResult:
        """
        Reset and re-initialize the video session after tracking failure.

        Discards the old session, creates a new one, and returns fresh masks.
        """
        self._session = None
        self._frame_idx = 0
        return self.initialize(frame, prompts)

    def segment(self, frame: np.ndarray) -> SegmentationResult:
        """
        Stateless convenience alias — aliases ``initialize()`` for API
        compatibility with the worker interface. Prefer ``initialize()``
        followed by ``step()`` for live tracking.
        """
        return self.initialize(frame)

    @property
    def session(self) -> Any | None:
        """The underlying Sam3VideoInferenceSession, or None if not initialized."""
        return self._session

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _segment_frame(self, frame: np.ndarray) -> SegmentationResult:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        inputs = self._processor(
            images=image,
            return_tensors="pt",
        ).to(self._device)

        with self._torch.inference_mode():
            outputs = self._model(
                inference_session=self._session,
                frame=inputs["pixel_values"][0],
                reverse=False,
            )
            # Session is updated in-place by the model; do NOT reassign from outputs.

        processed = self._processor.postprocess_outputs(
            self._session,
            outputs,
            original_sizes=inputs.get("original_sizes", [[image.size[1], image.size[0]]]),
        )

        # postprocess_outputs returns dict with keys: object_ids, scores, boxes, masks
        # object_ids/scores/boxes are 1-D tensors, masks is a list of (H,W) tensors
        object_ids_raw = processed.get("object_ids", [])
        scores_raw = processed.get("scores", [])
        masks_raw = processed.get("masks", [])
        boxes_raw = processed.get("boxes", [])

        # Normalize to python lists / numpy
        if hasattr(object_ids_raw, "cpu"):
            object_ids_list = object_ids_raw.cpu().tolist()
        else:
            object_ids_list = list(object_ids_raw) if object_ids_raw else []
        if hasattr(scores_raw, "cpu"):
            scores_list = scores_raw.cpu().tolist()
        else:
            scores_list = list(scores_raw) if scores_raw else []
        if hasattr(boxes_raw, "cpu"):
            boxes_list = boxes_raw.cpu().tolist()
        else:
            boxes_list = list(boxes_raw) if boxes_raw else []

        segments: list[Segment] = []
        n = len(object_ids_list) if object_ids_list else 0
        for idx in range(n):
            obj_id = object_ids_list[idx]
            score = scores_list[idx] if idx < len(scores_list) else 1.0
            mask_t = masks_raw[idx] if idx < len(masks_raw) else None
            box = boxes_list[idx] if idx < len(boxes_list) else None
            if mask_t is None:
                continue
            mask_np = self._to_mask(mask_t, frame.shape[:2])
            area = int(mask_np.sum() // 255)
            if area < self.min_area:
                continue
            label = self._obj_id_to_label(obj_id)
            bbox = self._bbox_from_mask_and_box(mask_np, box)
            confidence = float(score) if isinstance(score, (int, float)) else 1.0
            segments.append(
                Segment(
                    mask=mask_np,
                    bbox=bbox,
                    area=area,
                    confidence=confidence,
                    label=label,
                )
            )
        segments.sort(key=lambda s: (s.confidence, s.area), reverse=True)
        return SegmentationResult(segments=segments)

    def _obj_id_to_label(self, obj_id: int) -> str:
        return f"obj_{obj_id}"

    @staticmethod
    def _to_mask(mask: Any, image_shape: tuple[int, int]) -> np.ndarray:
        if hasattr(mask, "detach"):
            mask_np = mask.detach().cpu().numpy()
        else:
            mask_np = np.asarray(mask)
        if mask_np.dtype != bool:
            mask_np = mask_np > 0
        mask_np = mask_np.astype(np.uint8) * 255
        if mask_np.shape[:2] != image_shape[:2]:
            mask_np = cv2.resize(
                mask_np,
                (image_shape[1], image_shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        return mask_np

    @staticmethod
    def _bbox_from_mask_and_box(mask: np.ndarray, box: Any) -> tuple[int, int, int, int]:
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

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            return "cuda" if self._torch.cuda.is_available() else "cpu"
        if device == "rocm":
            if not self._torch.cuda.is_available():
                raise RuntimeError("Requested ROCm, but torch.cuda.is_available() is false.")
            return "cuda"
        return device
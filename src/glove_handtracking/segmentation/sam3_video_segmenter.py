from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np
from PIL import Image

from glove_handtracking.segmentation.models import Segment, SegmentationResult

log = logging.getLogger(__name__)


class Sam3VideoSegmenter:
    """
    Stateful video-segmenter backend using :class:`Sam3VideoModel`.

    This is the **primary tracker** for glove tracking: it owns an inference
    session with video memory and propagates object masks across frames.
    Use :meth:`initialize` on the first keyframe, then :meth:`step` on each
    subsequent frame. Use :meth:`repair` to re-initialize after tracking loss.

    **Key properties**

    * ``is_stateful_video = True`` — signals to the app loop that this
      segmenter is a video tracker, not a stateless image segmenter.
      The app loop should call ``step()`` every processed frame and
      **not** use ``TemporalMaskTracker`` alongside this backend.
    * ``max_masks`` — pre-filter top-K masks by score **before** CPU
      transfer so we avoid expensive ``.cpu().numpy()`` on discarded masks.

    **ROCm stability notes**

    * All GPU → CPU transfers are preceded by an explicit
      ``torch.cuda.synchronize()`` to avoid HSA race conditions.
    * The processor is called with ``return_tensors="pt"`` only (no mixed
      NumPy/Torch paths) to keep tensor ownership clear.
    * ``torch.cuda.empty_cache()`` is called periodically (every
      ``_gc_interval`` frames) to mitigate MIOpen kernel-cache bloat on
      AMD GPUs.
    * Output mask tensors are filtered **on GPU** before any CPU transfer.
    """

    name = "sam3-video"
    is_stateful_video = True

    def __init__(
        self,
        model_path: str,
        prompts: list[str],
        device: str = "auto",
        torch_dtype: str = "auto",
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
        min_area: int = 700,
        max_masks: int = 3,
        gc_interval: int = 60,
    ) -> None:
        if not model_path:
            raise ValueError("model_path is required")
        self.model_path = model_path
        self.prompts = prompts or ["blue glove", "black glove", "gloved hand"]
        self.threshold = threshold
        self.mask_threshold = mask_threshold
        self.min_area = min_area
        self.max_masks = max(max_masks, 1)
        self.gc_interval = gc_interval

        import torch  # noqa: PLC0415

        self._torch = torch
        self._device = self._resolve_device(device)
        self._dtype = self._resolve_dtype(torch_dtype)
        self._is_rocm = self._torch.version.hip is not None

        from transformers import Sam3VideoModel, Sam3VideoProcessor  # noqa: PLC0415

        # On ROCm, the cv_utils kernels (CUDA-only) will always fail to load.
        # Patch the loader to skip the attempt and use CPU fallbacks, which
        # avoids noisy warning logs on every SAM3-video session.
        if self._is_rocm:
            _patch_cv_utils_loader()

        self._model = Sam3VideoModel.from_pretrained(model_path).to(self._device, dtype=self._dtype)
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
        and returns initial segmentation masks.  Call this **once** on
        the first frame the tracker should start from.
        """
        self._frame_idx = 0
        self._session = self._processor.init_video_session(
            inference_device=self._device,
            dtype=self._dtype,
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
                "Video session not initialized.  Call ``initialize()`` on the "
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
        **Do not call** — use :meth:`initialize` / :meth:`step` instead.

        This raises ``TypeError`` because SAM3 video segmenters are
        stateful and cannot be used through the stateless ``segment()``
        interface.  The app loop should check ``is_stateful_video`` and
        dispatch to ``initialize()`` / ``step()`` accordingly.
        """
        raise TypeError(
            f"{type(self).__name__} is a stateful video segmenter and does not "
            "support a stateless segment() API.  Call initialize() or step() instead."
        )

    @property
    def session(self) -> Any | None:
        """The underlying ``Sam3VideoInferenceSession``, or ``None`` if not initialized."""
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
            # Session is updated **in-place** by the model; do NOT reassign.

        # Synchronize GPU before touching output tensors on CPU.
        # This is critical on ROCm to avoid HSA race conditions during the
        # implicit sync triggered by .cpu() / .tolist() / .numpy() calls.
        # On CUDA it is also correct and cheap when the device is idle.
        self._torch.cuda.synchronize(self._device)

        processed = self._processor.postprocess_outputs(
            self._session,
            outputs,
            original_sizes=inputs.get("original_sizes", [[image.size[1], image.size[0]]]),
        )

        object_ids_raw = processed.get("object_ids", [])
        scores_raw = processed.get("scores", [])
        masks_raw = processed.get("masks", [])
        boxes_raw = processed.get("boxes", [])

        # ---- Pre-filter top-K by score ON GPU (avoid CPU transfers for
        #      discarded masks) ----
        if hasattr(scores_raw, "cpu"):
            # Move scores to CPU early — they are small (K scalars).
            scores_list = scores_raw.cpu().tolist()
        else:
            scores_list = list(scores_raw) if scores_raw else []

        if hasattr(object_ids_raw, "cpu"):
            object_ids_list = object_ids_raw.cpu().tolist()
        else:
            object_ids_list = list(object_ids_raw) if object_ids_raw else []

        n = len(object_ids_list) if object_ids_list else 0
        if n == 0:
            return SegmentationResult(segments=[])

        idx_by_score = sorted(
            range(n),
            key=lambda i: scores_list[i] if i < len(scores_list) else 0.0,
            reverse=True,
        )
        top_indices = set(idx_by_score[: self.max_masks])

        # ---- Convert boxes lazily (only for top-K) ----
        if hasattr(boxes_raw, "cpu"):
            boxes_list = boxes_raw.cpu().tolist()
        else:
            boxes_list = list(boxes_raw) if boxes_raw else []

        segments: list[Segment] = []
        for idx in top_indices:
            if idx >= len(masks_raw):
                continue
            obj_id = object_ids_list[idx] if idx < len(object_ids_list) else 0
            score = scores_list[idx] if idx < len(scores_list) else 1.0
            mask_t = masks_raw[idx]
            box = boxes_list[idx] if idx < len(boxes_list) else None
            if mask_t is None:
                continue

            mask_np = self._to_mask(mask_t, frame.shape[:2])
            area = int(mask_np.sum() // 255)
            if area < self.min_area:
                continue
            bbox = self._bbox_from_mask_and_box(mask_np, box)
            segments.append(
                Segment(
                    mask=mask_np,
                    bbox=bbox,
                    area=area,
                    confidence=float(score) if isinstance(score, (int, float)) else 1.0,
                    label=self._obj_id_to_label(obj_id),
                )
            )
        segments.sort(key=lambda s: (s.confidence, s.area), reverse=True)

        # Periodic GPU cache cleanup to mitigate MIOpen kernel-cache bloat.
        if self._is_rocm and self._frame_idx % self.gc_interval == 0:
            self._torch.cuda.empty_cache()

        return SegmentationResult(segments=segments)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _obj_id_to_label(obj_id: int) -> str:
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

    def _resolve_dtype(self, dtype_str: str) -> torch.dtype | None:  # noqa: F821
        if dtype_str == "auto":
            return self._torch.float32
        return {
            "fp32": self._torch.float32,
            "bf16": self._torch.bfloat16,
            "fp16": self._torch.float16,
        }.get(dtype_str, self._torch.float32)


def _patch_cv_utils_loader() -> None:
    """Monkey-patch transformers SAM3 cv_utils kernel loader to skip on ROCm.

    The ``kernels-community/cv-utils`` package only ships CUDA builds;
    on ROCm the import fails with a noisy warning.  The SAM3 model already
    falls back to pure-PyTorch / CPU paths when the kernel is unavailable,
    so skipping the load attempt is safe.
    """
    try:
        import transformers.models.sam3_video.modeling_sam3_video as _sam3_mod  # noqa: PLC0415
    except Exception:
        return

    if getattr(_sam3_mod, "cv_utils_kernel", None) is not None:
        # Already attempted loading; don't touch it.
        return

    def _noop_loader() -> None:
        _sam3_mod.cv_utils_kernel = False  # type: ignore[attr-defined]

    _sam3_mod._load_cv_utils_kernel_once = _noop_loader  # type: ignore[attr-defined]

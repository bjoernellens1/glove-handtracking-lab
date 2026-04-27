from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2


class SessionRecorder:
    def __init__(self, session_dir: Path | None) -> None:
        self.session_dir = session_dir

    @property
    def enabled(self) -> bool:
        return self.session_dir is not None

    def record_failure(
        self,
        frame_id: int,
        timestamp_ms: float,
        raw_image,
        processed_image,
        profile: dict[str, Any],
        raw_metrics: dict[str, Any],
        processed_metrics: dict[str, Any],
        note: str = "",
    ) -> Path | None:
        if self.session_dir is None:
            return None
        stem = f"frame_{frame_id:06d}"
        raw_path = self.session_dir / "raw" / f"{stem}.png"
        processed_path = self.session_dir / "processed" / f"{stem}.png"
        metadata_path = self.session_dir / "metadata" / f"{stem}.json"
        cv2.imwrite(str(raw_path), raw_image)
        cv2.imwrite(str(processed_path), processed_image)
        metadata = {
            "frame_id": frame_id,
            "timestamp_ms": timestamp_ms,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "preprocessing_profile": profile,
            "raw_metrics": raw_metrics,
            "processed_metrics": processed_metrics,
            "occlusion_flag": None,
            "manual_note": note,
            "raw_frame_path": str(raw_path),
            "processed_frame_path": str(processed_path),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata_path


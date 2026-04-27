from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class SliderSpec:
    label: str
    path: tuple[str, ...]
    minimum: float
    maximum: float
    step: float
    suffix: str = ""


class TrackbarUI:
    """OpenCV-rendered sliders with readable labels.

    OpenCV's native createTrackbar API does not support robust custom text layout
    next to each slider. This custom control keeps everything readable and avoids
    Qt font/plugin issues from OpenCV wheels.
    """

    def __init__(self, window_name: str, initial_config: dict[str, Any], visible: bool = True) -> None:
        self.window_name = window_name
        self.config = deepcopy(initial_config)
        self.visible = visible
        self.width = 1180
        self.row_height = 34
        self.header_height = 76
        self.slider_x = 380
        self.slider_w = 600
        self.active_index: int | None = None
        self.specs = self._specs()
        self.height = self.header_height + len(self.specs) * self.row_height + 26
        if self.visible:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, self.width, min(self.height + 70, 980))
            cv2.setMouseCallback(self.window_name, self._on_mouse)

    def read_config(self) -> dict[str, Any]:
        return deepcopy(self.config)

    def set_config(self, config: dict[str, Any]) -> None:
        self.config = deepcopy(config)

    def render_labels(self, config: dict[str, Any] | None = None) -> None:
        if config is not None:
            self.config = deepcopy(config)
        if not self.visible:
            return
        panel = np.full((self.height, self.width, 3), (246, 246, 238), dtype=np.uint8)
        self._draw_header(panel)
        for index, spec in enumerate(self.specs):
            self._draw_slider(panel, index, spec)
        cv2.imshow(self.window_name, panel)

    def _draw_header(self, panel: np.ndarray) -> None:
        cv2.putText(
            panel,
            "Tuning Sliders",
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.86,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            "Click or drag a slider. Labels, values, and ranges are drawn directly next to controls.",
            (20, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (70, 70, 70),
            1,
            cv2.LINE_AA,
        )

    def _draw_slider(self, panel: np.ndarray, index: int, spec: SliderSpec) -> None:
        y = self.header_height + index * self.row_height
        center_y = y + 17
        value = float(self._get_value(spec.path))
        normalized = (value - spec.minimum) / (spec.maximum - spec.minimum)
        normalized = max(0.0, min(1.0, normalized))
        knob_x = int(self.slider_x + normalized * self.slider_w)

        if index % 2 == 0:
            cv2.rectangle(panel, (0, y), (self.width, y + self.row_height), (238, 238, 230), -1)

        cv2.putText(
            panel,
            spec.label,
            (20, center_y + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (35, 35, 35),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            self._format_value(value, spec),
            (225, center_y + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 78, 140),
            2,
            cv2.LINE_AA,
        )

        cv2.line(
            panel,
            (self.slider_x, center_y),
            (self.slider_x + self.slider_w, center_y),
            (150, 150, 150),
            4,
            cv2.LINE_AA,
        )
        cv2.line(
            panel,
            (self.slider_x, center_y),
            (knob_x, center_y),
            (0, 150, 220),
            5,
            cv2.LINE_AA,
        )
        cv2.circle(panel, (knob_x, center_y), 10, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(panel, (knob_x, center_y), 10, (90, 90, 90), 1, cv2.LINE_AA)
        cv2.putText(
            panel,
            f"{self._format_number(spec.minimum)} .. {self._format_number(spec.maximum)}",
            (self.slider_x + self.slider_w + 28, center_y + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (85, 85, 85),
            1,
            cv2.LINE_AA,
        )

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.active_index = self._row_at(y)
            if self.active_index is not None:
                self._set_from_mouse(self.active_index, x)
        elif event == cv2.EVENT_MOUSEMOVE and self.active_index is not None:
            self._set_from_mouse(self.active_index, x)
        elif event == cv2.EVENT_LBUTTONUP:
            if self.active_index is not None:
                self._set_from_mouse(self.active_index, x)
            self.active_index = None

    def _row_at(self, y: int) -> int | None:
        index = (y - self.header_height) // self.row_height
        if 0 <= index < len(self.specs):
            return int(index)
        return None

    def _set_from_mouse(self, index: int, x: int) -> None:
        spec = self.specs[index]
        ratio = (x - self.slider_x) / self.slider_w
        ratio = max(0.0, min(1.0, ratio))
        value = spec.minimum + ratio * (spec.maximum - spec.minimum)
        value = round(value / spec.step) * spec.step
        if spec.step >= 1:
            value = int(value)
        self._set_value(spec.path, value)

    def _get_value(self, path: tuple[str, ...]) -> Any:
        node: Any = self.config
        for key in path:
            node = node[key]
        return node

    def _set_value(self, path: tuple[str, ...], value: Any) -> None:
        node: Any = self.config
        for key in path[:-1]:
            node = node[key]
        if isinstance(node[path[-1]], bool):
            node[path[-1]] = bool(round(float(value)))
        else:
            node[path[-1]] = value

    @staticmethod
    def _format_value(value: float, spec: SliderSpec) -> str:
        if spec.maximum == 1 and spec.minimum == 0 and spec.step == 1:
            return "on" if bool(round(value)) else "off"
        return f"{TrackbarUI._format_number(value)}{spec.suffix}"

    @staticmethod
    def _format_number(value: float) -> str:
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        return f"{value:.1f}"

    @staticmethod
    def _specs() -> list[SliderSpec]:
        return [
            SliderSpec("Hue shift", ("preprocessing", "hsv", "hue_shift"), -90, 90, 1, " deg"),
            SliderSpec("Saturation", ("preprocessing", "hsv", "saturation_percent"), 0, 300, 1, " %"),
            SliderSpec("Brightness / value", ("preprocessing", "hsv", "value_percent"), 0, 300, 1, " %"),
            SliderSpec("Contrast", ("preprocessing", "contrast_percent"), 0, 300, 1, " %"),
            SliderSpec("Gamma", ("preprocessing", "gamma"), 0.2, 3.0, 0.1),
            SliderSpec("Blur radius", ("preprocessing", "blur"), 0, 20, 1),
            SliderSpec("Sharpen", ("preprocessing", "sharpen_percent"), 0, 300, 1, " %"),
            SliderSpec("Negative colors", ("preprocessing", "negate"), 0, 1, 1),
            SliderSpec("Crop enabled", ("preprocessing", "crop", "enabled"), 0, 1, 1),
            SliderSpec("Crop X", ("preprocessing", "crop", "x"), 0, 4000, 1, " px"),
            SliderSpec("Crop Y", ("preprocessing", "crop", "y"), 0, 4000, 1, " px"),
            SliderSpec("Crop width", ("preprocessing", "crop", "w"), 0, 4000, 1, " px"),
            SliderSpec("Crop height", ("preprocessing", "crop", "h"), 0, 4000, 1, " px"),
            SliderSpec("Mask enabled", ("preprocessing", "mask", "enabled"), 0, 1, 1),
            SliderSpec("Mask hue min", ("preprocessing", "mask", "h_min"), 0, 179, 1),
            SliderSpec("Mask hue max", ("preprocessing", "mask", "h_max"), 0, 179, 1),
            SliderSpec("Mask sat min", ("preprocessing", "mask", "s_min"), 0, 255, 1),
            SliderSpec("Mask sat max", ("preprocessing", "mask", "s_max"), 0, 255, 1),
            SliderSpec("Mask val min", ("preprocessing", "mask", "v_min"), 0, 255, 1),
            SliderSpec("Mask val max", ("preprocessing", "mask", "v_max"), 0, 255, 1),
            SliderSpec("Morph open", ("preprocessing", "mask", "morph_open"), 0, 20, 1),
            SliderSpec("Morph close", ("preprocessing", "mask", "morph_close"), 0, 20, 1),
            SliderSpec("Mask overlay enabled", ("preprocessing", "mask", "overlay_enabled"), 0, 1, 1),
            SliderSpec("Mask overlay", ("preprocessing", "mask", "overlay_alpha_percent"), 0, 100, 1, " %"),
            SliderSpec("Segment colorize", ("preprocessing", "segment_colorize", "enabled"), 0, 1, 1),
            SliderSpec("Skin hue target", ("preprocessing", "segment_colorize", "target_hue"), 0, 40, 1),
            SliderSpec(
                "Skin saturation",
                ("preprocessing", "segment_colorize", "target_saturation"),
                0,
                180,
                1,
            ),
            SliderSpec(
                "Skin brightness",
                ("preprocessing", "segment_colorize", "value_percent"),
                50,
                180,
                1,
                " %",
            ),
            SliderSpec("Skin min value", ("preprocessing", "segment_colorize", "min_value"), 0, 255, 1),
            SliderSpec("Skin blend", ("preprocessing", "segment_colorize", "alpha_percent"), 0, 100, 1, " %"),
            SliderSpec("Skin edge feather", ("preprocessing", "segment_colorize", "feather"), 0, 20, 1),
        ]

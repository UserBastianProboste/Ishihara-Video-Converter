"""
Module: showcase
Description: Technical Showcase 1280x720 compositor with PiP, HUD, and live CIE plot.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v2.0.0]: Initial implementation.
- 2026-12-10 [v2.1.0]: Support selectable display/PiP simulation modes and explicit HUD labels.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from ishihara_converter.colorimetry import rgb_to_cie_xy
from ishihara_converter.models import (
    VISION_AXIS_LABELS,
    VISION_SHORT_LABELS,
    ValidationError,
    VisionSimulationMode,
    deficiency_to_sim_mode,
)
from ishihara_converter.renderer import IshiharaRenderer, crop_center_square

SHOWCASE_WIDTH = 1280
SHOWCASE_HEIGHT = 720

# Zinc dark theme colors in OpenCV BGR byte order.
_BGR_ROOT = (11, 9, 9)
_BGR_SURFACE = (27, 24, 24)
_BGR_BORDER = (70, 63, 63)
_BGR_GRID = (48, 44, 44)
_BGR_TEXT = (250, 250, 250)
_BGR_MUTED = (170, 161, 161)
_BGR_ACCENT = (250, 165, 96)
_BGR_LINE = (220, 220, 220)

_CIE_X_MIN = 0.05
_CIE_X_MAX = 0.72
_CIE_Y_MIN = 0.05
_CIE_Y_MAX = 0.72

_SRGB_PRIMARIES_XY: tuple[tuple[float, float], ...] = (
    (0.64, 0.33),
    (0.30, 0.60),
    (0.15, 0.06),
)


class ShowcaseCompositor:
    """Renders 1280x720 diagnostic frames combining main plate, PiP, HUD, and CIE plot."""

    def __init__(
        self,
        renderer: IshiharaRenderer,
        fps: float,
        total_frames: int,
        *,
        display_mode: VisionSimulationMode | None = None,
        pip_mode: VisionSimulationMode | None = None,
    ) -> None:
        self._renderer = renderer
        self._fps = max(1.0, float(fps))
        self._total_frames = max(1, int(total_frames))

        cfg = renderer.config
        if display_mode is not None:
            self.display_mode = display_mode
        elif cfg.inverse_mode:
            self.display_mode = deficiency_to_sim_mode(cfg.deficiency)
        else:
            self.display_mode = VisionSimulationMode.NORMAL

        if pip_mode is not None:
            if pip_mode == self.display_mode:
                raise ValidationError(
                    "Showcase pip_mode cannot duplicate display_mode"
                )
            self.pip_mode = pip_mode
        elif self.display_mode != VisionSimulationMode.NORMAL:
            self.pip_mode = VisionSimulationMode.NORMAL
        else:
            self.pip_mode = deficiency_to_sim_mode(cfg.deficiency)

        self._plot_x = 720
        self._plot_y = 465
        self._plot_w = 540
        self._plot_h = 235
        self._base_template = self._build_base_template()
        self._fg_cie = rgb_to_cie_xy(self._renderer.palette.fg_rgb)
        self._bg_cie = rgb_to_cie_xy(self._renderer.palette.bg_rgb)

    def _cie_to_plot_px(self, cx: float, cy: float) -> tuple[int, int]:
        pad_l = 48
        pad_r = 18
        pad_t = 34
        pad_b = 26
        inner_w = self._plot_w - pad_l - pad_r
        inner_h = self._plot_h - pad_t - pad_b
        nx = (cx - _CIE_X_MIN) / (_CIE_X_MAX - _CIE_X_MIN)
        ny = (cy - _CIE_Y_MIN) / (_CIE_Y_MAX - _CIE_Y_MIN)
        px = int(round(self._plot_x + pad_l + np.clip(nx, 0.0, 1.0) * inner_w))
        py = int(round(self._plot_y + pad_t + (1.0 - np.clip(ny, 0.0, 1.0)) * inner_h))
        return px, py

    def _build_base_template(self) -> NDArray[np.uint8]:
        canvas = np.full((SHOWCASE_HEIGHT, SHOWCASE_WIDTH, 3), _BGR_ROOT, dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX

        cv2.rectangle(canvas, (18, 18), (701, 701), _BGR_SURFACE, -1)
        cv2.rectangle(canvas, (18, 18), (701, 701), _BGR_BORDER, 1)

        cv2.rectangle(canvas, (720, 20), (982, 270), _BGR_SURFACE, -1)
        cv2.rectangle(canvas, (720, 20), (982, 270), _BGR_BORDER, 1)
        cv2.putText(canvas, "ORIGINAL INPUT", (732, 42), font, 0.46, _BGR_MUTED, 1, cv2.LINE_AA)

        pip_title = f"SIM: {VISION_SHORT_LABELS[self.pip_mode]}"
        cv2.rectangle(canvas, (998, 20), (1260, 270), _BGR_SURFACE, -1)
        cv2.rectangle(canvas, (998, 20), (1260, 270), _BGR_BORDER, 1)
        cv2.putText(canvas, pip_title, (1008, 42), font, 0.44, _BGR_ACCENT, 1, cv2.LINE_AA)

        cv2.rectangle(canvas, (720, 285), (1260, 450), _BGR_SURFACE, -1)
        cv2.rectangle(canvas, (720, 285), (1260, 450), _BGR_BORDER, 1)

        cfg = self._renderer.config
        axis_label = VISION_AXIS_LABELS[cfg.deficiency]
        cv2.putText(canvas, axis_label, (734, 308), font, 0.50, _BGR_ACCENT, 1, cv2.LINE_AA)
        cv2.line(canvas, (734, 316), (1246, 316), _BGR_BORDER, 1)

        view_line = (
            f"MAIN: {VISION_SHORT_LABELS[self.display_mode]} | "
            f"PIP: {VISION_SHORT_LABELS[self.pip_mode]}"
        )
        mode_str = "INVERSE CAMO" if cfg.inverse_mode else "STANDARD"
        dither_str = "ON" if cfg.dithering else "OFF"
        line1 = f"MODE: {mode_str} | PALETTE: {cfg.palette_preset.value.upper()}"
        line2 = (
            f"DOTS: {self._renderer.mesh.dot_count} | "
            f"RADII: {cfg.min_radius}-{cfg.max_radius}px | "
            f"JITTER: {cfg.jitter_strength:.2f} | DITHER: {dither_str}"
        )
        line3 = (
            f"LUMA VAR: {self._renderer.palette.luminance_variance:.4f} | "
            f"SEED: {cfg.seed} | THRESH: {cfg.threshold}"
        )
        cv2.putText(canvas, view_line, (734, 338), font, 0.42, _BGR_ACCENT, 1, cv2.LINE_AA)
        cv2.putText(canvas, line1, (734, 362), font, 0.42, _BGR_TEXT, 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (734, 386), font, 0.42, _BGR_TEXT, 1, cv2.LINE_AA)
        cv2.putText(canvas, line3, (734, 410), font, 0.42, _BGR_MUTED, 1, cv2.LINE_AA)

        px0, py0 = self._plot_x, self._plot_y
        px1, py1 = px0 + self._plot_w, py0 + self._plot_h
        cv2.rectangle(canvas, (px0, py0), (px1, py1), _BGR_SURFACE, -1)
        cv2.rectangle(canvas, (px0, py0), (px1, py1), _BGR_BORDER, 1)
        cv2.putText(
            canvas,
            "CIE 1931 (x, y) CONFUSION AXIS TELEMETRY",
            (px0 + 14, py0 + 22),
            font,
            0.46,
            _BGR_ACCENT,
            1,
            cv2.LINE_AA,
        )

        for tick in (0.15, 0.30, 0.45, 0.60):
            gx0, gy0 = self._cie_to_plot_px(tick, _CIE_Y_MIN)
            gx1, gy1 = self._cie_to_plot_px(tick, _CIE_Y_MAX)
            cv2.line(canvas, (gx0, gy0), (gx1, gy1), _BGR_GRID, 1)
            cv2.putText(
                canvas, f"{tick:.2f}", (gx0 - 14, gy0 + 16), font, 0.34, _BGR_MUTED, 1, cv2.LINE_AA
            )

            hx0, hy0 = self._cie_to_plot_px(_CIE_X_MIN, tick)
            hx1, hy1 = self._cie_to_plot_px(_CIE_X_MAX, tick)
            cv2.line(canvas, (hx0, hy0), (hx1, hy1), _BGR_GRID, 1)
            cv2.putText(
                canvas, f"{tick:.2f}", (hx0 - 34, hy0 + 4), font, 0.34, _BGR_MUTED, 1, cv2.LINE_AA
            )

        tri_pts = np.array(
            [self._cie_to_plot_px(x, y) for x, y in _SRGB_PRIMARIES_XY],
            dtype=np.int32,
        )
        cv2.polylines(
            canvas, [tri_pts], isClosed=True, color=_BGR_BORDER, thickness=1, lineType=cv2.LINE_AA
        )
        return canvas

    def compose_frame(
        self,
        source_bgr: NDArray[np.uint8],
        frame_index: int,
    ) -> NDArray[np.uint8]:
        """Compose a single 1280x720 technical showcase BGR frame."""
        canvas = self._base_template.copy()

        main_plate = self._renderer.render_frame_for_mode(
            source_bgr, self.display_mode, return_bgra=False, frame_index=frame_index
        )
        pip_plate = self._renderer.render_frame_for_mode(
            source_bgr, self.pip_mode, return_bgra=False, frame_index=frame_index
        )
        orig_square = crop_center_square(source_bgr, 204)

        canvas[20:700, 20:700] = cv2.resize(main_plate, (680, 680), interpolation=cv2.INTER_AREA)
        canvas[54:258, 749:953] = orig_square
        canvas[54:258, 1027:1231] = cv2.resize(pip_plate, (204, 204), interpolation=cv2.INTER_AREA)

        elapsed_s = float(frame_index) / self._fps
        frame_line = (
            f"FRAME: {frame_index + 1:05d}/{self._total_frames:05d} | "
            f"TIME: {elapsed_s:06.2f}s | FPS: {self._fps:.2f}"
        )
        cv2.putText(
            canvas,
            frame_line,
            (734, 438),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            _BGR_ACCENT,
            1,
            cv2.LINE_AA,
        )

        is_fg = self._renderer.classify_frame(source_bgr)
        if self._renderer.mesh.dot_count > 0:
            fg_indices = np.unique(self._renderer.mesh.fg_palette_idx[is_fg])
            bg_indices = np.unique(self._renderer.mesh.bg_palette_idx[~is_fg])

            fg_xy = (
                self._fg_cie[fg_indices]
                if fg_indices.size > 0
                else np.zeros((0, 2), dtype=np.float32)
            )
            bg_xy = (
                self._bg_cie[bg_indices]
                if bg_indices.size > 0
                else np.zeros((0, 2), dtype=np.float32)
            )

            for idx in bg_indices:
                px, py = self._cie_to_plot_px(
                    float(self._bg_cie[idx, 0]), float(self._bg_cie[idx, 1])
                )
                rgb = self._renderer.palette.bg_rgb[idx]
                bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
                cv2.circle(canvas, (px, py), 4, bgr, -1, cv2.LINE_AA)

            for idx in fg_indices:
                px, py = self._cie_to_plot_px(
                    float(self._fg_cie[idx, 0]), float(self._fg_cie[idx, 1])
                )
                rgb = self._renderer.palette.fg_rgb[idx]
                bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
                cv2.circle(canvas, (px, py), 4, bgr, -1, cv2.LINE_AA)

            if fg_xy.shape[0] > 0 and bg_xy.shape[0] > 0:
                c_fg = self._cie_to_plot_px(
                    float(np.mean(fg_xy[:, 0])), float(np.mean(fg_xy[:, 1]))
                )
                c_bg = self._cie_to_plot_px(
                    float(np.mean(bg_xy[:, 0])), float(np.mean(bg_xy[:, 1]))
                )
                cv2.line(canvas, c_fg, c_bg, _BGR_LINE, 1, cv2.LINE_AA)
                cv2.circle(canvas, c_fg, 5, _BGR_TEXT, 1, cv2.LINE_AA)
                cv2.circle(canvas, c_bg, 5, _BGR_TEXT, 1, cv2.LINE_AA)

        return canvas

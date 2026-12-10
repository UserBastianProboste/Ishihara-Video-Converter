"""
Module: renderer
Description: Center-square frame cropping and vectorized kinetic Ishihara renderer.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add jitter, ordered dithering, presets, and plate detail export.
- 2026-12-10 [v2.1.0]: Add render_frame_for_mode for arbitrary vision simulation outputs.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from ishihara_converter.circle_packer import pack_circles
from ishihara_converter.colorimetry import (
    MetamericPalette,
    generate_metameric_palette,
    simulate_vision_rgb,
)
from ishihara_converter.models import (
    BackgroundMode,
    CircleMesh,
    RenderConfig,
    ValidationError,
    VisionSimulationMode,
    deficiency_to_sim_mode,
)


def crop_center_square(
    frame_bgr: NDArray[np.uint8],
    output_size: int,
) -> NDArray[np.uint8]:
    """Crop the largest centered 1:1 square from frame_bgr and resize to output_size."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        raise ValidationError(
            f"Expected 3-channel BGR frame, got shape {frame_bgr.shape}"
        )
    if output_size < 128:
        raise ValidationError(f"output_size must be >= 128, got {output_size}")

    height, width = frame_bgr.shape[:2]
    side = min(height, width)
    y0 = (height - side) // 2
    x0 = (width - side) // 2
    cropped = frame_bgr[y0 : y0 + side, x0 : x0 + side, :3]

    if side == output_size:
        return np.ascontiguousarray(cropped)

    interp = cv2.INTER_AREA if side > output_size else cv2.INTER_LINEAR
    resized = cv2.resize(cropped, (output_size, output_size), interpolation=interp)
    return np.ascontiguousarray(resized)


class IshiharaRenderer:
    """Temporally stable Ishihara plate renderer with optional jitter and dithering."""

    def __init__(self, config: RenderConfig) -> None:
        self.config = config
        self.palette: MetamericPalette = generate_metameric_palette(
            deficiency=config.deficiency,
            num_pairs=32,
            seed=config.seed,
            preset=config.palette_preset,
            inverse_mode=config.inverse_mode,
        )
        self.mesh: CircleMesh = pack_circles(
            size=config.output_size,
            min_radius=config.min_radius,
            max_radius=config.max_radius,
            density=config.density,
            palette_size=self.palette.size,
            seed=config.seed,
        )

        size = config.output_size
        self._label_map = np.zeros((size, size), dtype=np.int32)
        for idx in range(self.mesh.dot_count):
            cv2.circle(
                self._label_map,
                (int(self.mesh.centers_x[idx]), int(self.mesh.centers_y[idx])),
                int(self.mesh.radii[idx]),
                idx + 1,
                -1,
            )

        self._flat_labels = self._label_map.ravel()
        counts = np.bincount(self._flat_labels, minlength=self.mesh.dot_count + 1)
        self._pixel_counts = np.maximum(counts, 1).astype(np.float32)

        yy, xx = np.ogrid[:size, :size]
        center = size * 0.5
        self._plate_mask = (
            (xx - center) ** 2 + (yy - center) ** 2
        ) <= self.mesh.plate_radius ** 2

        self._fg_rgb_per_dot = self.palette.fg_rgb[self.mesh.fg_palette_idx]
        self._bg_rgb_per_dot = self.palette.bg_rgb[self.mesh.bg_palette_idx]
        self._fg_bgr_per_dot = self._fg_rgb_per_dot[:, ::-1]
        self._bg_bgr_per_dot = self._bg_rgb_per_dot[:, ::-1]

    def classify_frame(self, frame_bgr: NDArray[np.uint8]) -> NDArray[np.bool_]:
        """Compute per-dot foreground mask with optional ordered Bayer dithering."""
        square_bgr = crop_center_square(frame_bgr, self.config.output_size)
        gray = cv2.cvtColor(square_bgr, cv2.COLOR_BGR2GRAY)
        if self.mesh.dot_count == 0:
            return np.zeros((0,), dtype=np.bool_)

        sums = np.bincount(
            self._flat_labels,
            weights=gray.ravel(),
            minlength=self.mesh.dot_count + 1,
        )
        dot_means = sums[1:] / self._pixel_counts[1:]

        if self.config.dithering:
            low = float(self.config.threshold) - 64.0
            prob = np.clip((dot_means - low) / 128.0, 0.0, 1.0)
            if self.config.invert_mask:
                prob = 1.0 - prob
            return prob > self.mesh.dither_threshold

        if self.config.invert_mask:
            return dot_means < float(self.config.threshold)
        return dot_means >= float(self.config.threshold)

    def suggest_otsu_threshold(self, frame_bgr: NDArray[np.uint8]) -> int:
        """Estimate an Otsu luminance threshold over pixels inside the circular plate."""
        square_bgr = crop_center_square(frame_bgr, self.config.output_size)
        gray = cv2.cvtColor(square_bgr, cv2.COLOR_BGR2GRAY)
        plate_pixels = gray[self._plate_mask]
        if plate_pixels.size == 0:
            return 128
        otsu_value, _ = cv2.threshold(
            plate_pixels.reshape(-1, 1),
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        return int(round(float(otsu_value)))

    def compute_frame_geometry(
        self,
        frame_index: int = 0,
    ) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
        """Return (centers_x, centers_y, radii) for frame_index with bounded jitter."""
        if self.config.jitter_strength <= 0.0 or self.mesh.dot_count == 0:
            return self.mesh.centers_x, self.mesh.centers_y, self.mesh.radii

        strength = float(self.config.jitter_strength)
        pos_amp = min(2.0, max(0.5, 0.45 * self.mesh.min_gap_px)) * strength
        rad_amp = 0.8 * strength
        angle_pos = 0.35 * float(frame_index)
        angle_rad = 0.45 * float(frame_index)

        dx = pos_amp * np.sin(angle_pos + self.mesh.jitter_phase_x)
        dy = pos_amp * np.cos(angle_pos + self.mesh.jitter_phase_y)
        dr = rad_amp * np.sin(angle_rad + self.mesh.jitter_phase_r)

        xs = np.rint(self.mesh.centers_x.astype(np.float32) + dx).astype(np.int32)
        ys = np.rint(self.mesh.centers_y.astype(np.float32) + dy).astype(np.int32)
        rs = np.clip(
            np.rint(self.mesh.radii.astype(np.float32) + dr).astype(np.int32),
            2,
            self.config.max_radius,
        )

        # Keep rim dots inside the circular boundary when jitter shifts them outward.
        center = self.config.output_size * 0.5
        dist_ctr = np.hypot(xs - center, ys - center)
        max_r_allowed = np.maximum(
            2, np.floor(self.mesh.plate_radius - dist_ctr).astype(np.int32)
        )
        rs = np.minimum(rs, max_r_allowed)
        return xs, ys, rs

    def render_plate_details(
        self,
        frame_bgr: NDArray[np.uint8],
        *,
        simulate_deficiency: bool = False,
        frame_index: int = 0,
    ) -> tuple[
        NDArray[np.bool_],
        NDArray[np.int32],
        NDArray[np.int32],
        NDArray[np.int32],
        NDArray[np.uint8],
    ]:
        """Return per-dot foreground mask, geometry arrays, and RGB dot colors."""
        is_fg = self.classify_frame(frame_bgr)
        xs, ys, rs = self.compute_frame_geometry(frame_index)
        dot_rgb = np.where(is_fg[:, None], self._fg_rgb_per_dot, self._bg_rgb_per_dot)
        if simulate_deficiency and dot_rgb.shape[0] > 0:
            dot_rgb = simulate_vision_rgb(
                dot_rgb, deficiency_to_sim_mode(self.config.deficiency)
            )
        return is_fg, xs, ys, rs, dot_rgb

    def render_frame_for_mode(
        self,
        frame_bgr: NDArray[np.uint8],
        mode: VisionSimulationMode,
        *,
        return_bgra: bool = False,
        frame_index: int = 0,
    ) -> NDArray[np.uint8]:
        """Render a frame as an Ishihara plate simulated under the given vision mode."""
        is_fg = self.classify_frame(frame_bgr)
        xs, ys, rs = self.compute_frame_geometry(frame_index)
        dot_bgr = np.where(is_fg[:, None], self._fg_bgr_per_dot, self._bg_bgr_per_dot)
        size = self.config.output_size

        if return_bgra:
            bgr_canvas = np.zeros((size, size, 3), dtype=np.uint8)
            alpha_canvas = np.zeros((size, size), dtype=np.uint8)
            for idx in range(self.mesh.dot_count):
                center = (int(xs[idx]), int(ys[idx]))
                radius = int(rs[idx])
                color = (
                    int(dot_bgr[idx, 0]),
                    int(dot_bgr[idx, 1]),
                    int(dot_bgr[idx, 2]),
                )
                cv2.circle(bgr_canvas, center, radius, color, -1, cv2.LINE_AA)
                cv2.circle(alpha_canvas, center, radius, 255, -1, cv2.LINE_AA)

            # Un-premultiply anti-aliased edge pixels to prevent dark halos on alpha.
            edge_mask = (alpha_canvas > 0) & (alpha_canvas < 255)
            if np.any(edge_mask):
                scale = 255.0 / alpha_canvas[edge_mask].astype(np.float32)[:, None]
                bgr_canvas[edge_mask] = np.clip(
                    np.round(bgr_canvas[edge_mask].astype(np.float32) * scale),
                    0.0,
                    255.0,
                ).astype(np.uint8)

            if mode != VisionSimulationMode.NORMAL:
                rgb_sim = simulate_vision_rgb(bgr_canvas[:, :, ::-1], mode)
                bgr_canvas = np.ascontiguousarray(rgb_sim[:, :, ::-1])

            return np.dstack((bgr_canvas, alpha_canvas))

        bg_val = 255 if self.config.background == BackgroundMode.WHITE else 0
        canvas = np.full((size, size, 3), bg_val, dtype=np.uint8)
        for idx in range(self.mesh.dot_count):
            center = (int(xs[idx]), int(ys[idx]))
            radius = int(rs[idx])
            color = (
                int(dot_bgr[idx, 0]),
                int(dot_bgr[idx, 1]),
                int(dot_bgr[idx, 2]),
            )
            cv2.circle(canvas, center, radius, color, -1, cv2.LINE_AA)

        if mode != VisionSimulationMode.NORMAL:
            rgb_sim = simulate_vision_rgb(canvas[:, :, ::-1], mode)
            canvas = np.ascontiguousarray(rgb_sim[:, :, ::-1])

        return canvas

    def render_frame(
        self,
        frame_bgr: NDArray[np.uint8],
        *,
        simulate_deficiency: bool = False,
        return_bgra: bool = False,
        frame_index: int = 0,
    ) -> NDArray[np.uint8]:
        """Render a single video frame in normal or target-deficiency simulated view."""
        mode = (
            deficiency_to_sim_mode(self.config.deficiency)
            if simulate_deficiency
            else VisionSimulationMode.NORMAL
        )
        return self.render_frame_for_mode(
            frame_bgr,
            mode,
            return_bgra=return_bgra,
            frame_index=frame_index,
        )

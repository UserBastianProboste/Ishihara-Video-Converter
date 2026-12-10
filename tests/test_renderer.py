"""
Module: test_renderer
Description: Unit tests for cropping, dithering, jitter, static PNG/SVG export, and Showcase HUD.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add dithering, jitter, static PNG/SVG, and Showcase tests.
- 2026-12-10 [v2.1.0]: Verify Showcase inverse-mode defaults and PiP mode validation.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from ishihara_converter.models import (
    BackgroundMode,
    RenderConfig,
    ValidationError,
    VisionDeficiency,
    VisionSimulationMode,
)
from ishihara_converter.renderer import IshiharaRenderer, crop_center_square
from ishihara_converter.showcase import SHOWCASE_HEIGHT, SHOWCASE_WIDTH, ShowcaseCompositor
from ishihara_converter.static_export import export_static_png, export_static_svg


def _synthetic_circle_frame(
    width: int,
    height: int,
    cx: int,
    cy: int,
    radius: int,
) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.circle(frame, (cx, cy), radius, (240, 240, 240), -1)
    return frame


def test_crop_center_square_landscape_and_portrait() -> None:
    """Verify centered 1:1 square extraction preserves center content."""
    landscape = np.zeros((240, 420, 3), dtype=np.uint8)
    landscape[:, 90:330] = (0, 255, 0)
    cropped_l = crop_center_square(landscape, 160)
    assert cropped_l.shape == (160, 160, 3)
    assert int(np.min(cropped_l[:, :, 1])) == 255

    portrait = np.zeros((420, 240, 3), dtype=np.uint8)
    portrait[90:330, :] = (255, 0, 0)
    cropped_p = crop_center_square(portrait, 160)
    assert cropped_p.shape == (160, 160, 3)
    assert int(np.min(cropped_p[:, :, 0])) == 255


def test_static_deuteranopia_camouflage_and_kinetic_reveal() -> None:
    """Verify static figure invisibility under deuteranopia and reveal via frame motion."""
    cfg = RenderConfig(
        deficiency=VisionDeficiency.DEUTERANOPIA,
        min_radius=5,
        max_radius=12,
        density=0.80,
        background=BackgroundMode.BLACK,
        output_size=360,
        threshold=128,
        seed=77,
    )
    renderer = IshiharaRenderer(cfg)

    frame_t0 = _synthetic_circle_frame(480, 360, cx=200, cy=180, radius=75)
    frame_t1 = _synthetic_circle_frame(480, 360, cx=280, cy=180, radius=75)

    mask_t0 = renderer.classify_frame(frame_t0)
    mask_t1 = renderer.classify_frame(frame_t1)
    assert int(np.sum(mask_t0)) > 20
    assert int(np.sum(~mask_t0)) > 40

    normal_bgr = renderer.render_frame(frame_t0, simulate_deficiency=False)
    sim_bgr = renderer.render_frame(frame_t0, simulate_deficiency=True)
    sim_bgr_t1 = renderer.render_frame(frame_t1, simulate_deficiency=True)

    cx = renderer.mesh.centers_x
    cy = renderer.mesh.centers_y
    normal_dots = normal_bgr[cy, cx].astype(np.float64)
    sim_dots_t0 = sim_bgr[cy, cx].astype(np.float64)
    sim_dots_t1 = sim_bgr_t1[cy, cx].astype(np.float64)

    normal_diff = np.linalg.norm(
        np.mean(normal_dots[mask_t0], axis=0) - np.mean(normal_dots[~mask_t0], axis=0)
    )
    assert float(normal_diff) > 45.0

    sim_luma_t0 = sim_dots_t0 @ np.array([0.0722, 0.7152, 0.2126])
    mean_diff = abs(
        float(np.mean(sim_luma_t0[mask_t0])) - float(np.mean(sim_luma_t0[~mask_t0]))
    )
    intra_std = float(np.std(sim_luma_t0))
    assert intra_std > 12.0
    assert mean_diff < intra_std * 0.45

    stationary = mask_t0 == mask_t1
    changed = mask_t0 != mask_t1
    assert int(np.sum(stationary)) > 50
    assert int(np.sum(changed)) > 10
    assert float(np.max(np.abs(sim_dots_t0[stationary] - sim_dots_t1[stationary]))) == 0.0
    changed_delta = np.linalg.norm(sim_dots_t0[changed] - sim_dots_t1[changed], axis=1)
    assert float(np.mean(changed_delta)) > 20.0


def test_dithering_and_harmonic_jitter() -> None:
    """Verify ordered dithering produces mid-tone stippling and jitter stays bounded."""
    mid_gray = np.full((240, 240, 3), 120, dtype=np.uint8)
    no_dither = IshiharaRenderer(
        RenderConfig(output_size=240, threshold=128, dithering=False)
    )
    with_dither = IshiharaRenderer(
        RenderConfig(output_size=240, threshold=128, dithering=True, jitter_strength=0.8)
    )

    assert int(np.sum(no_dither.classify_frame(mid_gray))) == 0
    dither_mask = with_dither.classify_frame(mid_gray)
    assert 0 < int(np.sum(dither_mask)) < with_dither.mesh.dot_count

    xs0, ys0, rs0 = with_dither.compute_frame_geometry(0)
    xs5, ys5, rs5 = with_dither.compute_frame_geometry(5)
    assert not (np.array_equal(xs0, xs5) and np.array_equal(ys0, ys5))
    assert int(np.max(np.abs(xs5 - with_dither.mesh.centers_x))) <= 2
    assert int(np.max(np.abs(ys5 - with_dither.mesh.centers_y))) <= 2
    assert int(np.min(rs5)) >= 2


def test_static_png_svg_export_and_showcase_compositor(tmp_path: Path) -> None:
    """Verify static PNG/SVG generation and 1280x720 Showcase compositor output."""
    frame = _synthetic_circle_frame(320, 320, cx=160, cy=160, radius=70)
    renderer = IshiharaRenderer(
        RenderConfig(background=BackgroundMode.TRANSPARENT, output_size=240)
    )

    png_path = export_static_png(renderer, frame, tmp_path / "plate.png")
    assert png_path.is_file()
    with Image.open(png_path) as img:
        assert img.size == (240, 240)
        assert img.mode == "RGBA"

    svg_path = export_static_svg(renderer, frame, tmp_path / "plate.svg")
    assert svg_path.is_file()
    tree = ET.parse(svg_path)
    root = tree.getroot()
    circles = root.findall("{http://www.w3.org/2000/svg}circle")
    assert len(circles) == renderer.mesh.dot_count

    showcase = ShowcaseCompositor(renderer, fps=24.0, total_frames=48)
    assert showcase.display_mode == VisionSimulationMode.NORMAL
    assert showcase.pip_mode == VisionSimulationMode.DEUTERANOPIA
    composed = showcase.compose_frame(frame, frame_index=12)
    assert composed.shape == (SHOWCASE_HEIGHT, SHOWCASE_WIDTH, 3)
    assert composed.dtype == np.uint8


def test_showcase_inverse_mode_defaults_to_normal_pip_and_rejects_duplicate() -> None:
    """Verify inverse mode showcases target view on main and normal vision on PiP."""
    frame = _synthetic_circle_frame(320, 320, cx=160, cy=160, radius=70)
    inv_renderer = IshiharaRenderer(
        RenderConfig(
            deficiency=VisionDeficiency.DEUTERANOPIA,
            inverse_mode=True,
            output_size=240,
        )
    )
    inv_showcase = ShowcaseCompositor(inv_renderer, fps=24.0, total_frames=24)
    assert inv_showcase.display_mode == VisionSimulationMode.DEUTERANOPIA
    assert inv_showcase.pip_mode == VisionSimulationMode.NORMAL
    out = inv_showcase.compose_frame(frame, frame_index=0)
    assert out.shape == (SHOWCASE_HEIGHT, SHOWCASE_WIDTH, 3)

    custom_showcase = ShowcaseCompositor(
        inv_renderer,
        fps=24.0,
        total_frames=24,
        display_mode=VisionSimulationMode.DEUTERANOPIA,
        pip_mode=VisionSimulationMode.PROTANOPIA,
    )
    assert custom_showcase.pip_mode == VisionSimulationMode.PROTANOPIA

    with pytest.raises(ValidationError):
        ShowcaseCompositor(
            inv_renderer,
            fps=24.0,
            total_frames=24,
            display_mode=VisionSimulationMode.DEUTERANOPIA,
            pip_mode=VisionSimulationMode.DEUTERANOPIA,
        )

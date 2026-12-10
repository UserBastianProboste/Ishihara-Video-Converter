"""
Module: test_colorimetry
Description: Unit tests for 8-profile vision simulation, presets, inverse mode, CIE xy.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Cover 8 profiles, 4 presets, inverse mode, LUT simulator, CIE xy.
- 2026-12-10 [v2.1.1]: Assert inverse-mode SNR advantage for target deficiency over trichromats.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from ishihara_converter.colorimetry import (
    FastImageSimulator,
    generate_metameric_palette,
    linear_to_srgb,
    rgb_to_cie_xy,
    simulate_vision_rgb,
    srgb_to_linear,
)
from ishihara_converter.models import (
    PalettePreset,
    ValidationError,
    VisionDeficiency,
    VisionSimulationMode,
    deficiency_to_sim_mode,
)


def test_srgb_linear_round_trip() -> None:
    """Verify IEC 61966-2-1 transfer function round-trip accuracy."""
    samples = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    reconstructed = linear_to_srgb(srgb_to_linear(samples))
    assert float(np.max(np.abs(reconstructed - samples))) < 1e-6


@pytest.mark.parametrize("deficiency", list(VisionDeficiency))
@pytest.mark.parametrize("preset", list(PalettePreset))
def test_all_profiles_and_presets_standard_camouflage(
    deficiency: VisionDeficiency,
    preset: PalettePreset,
) -> None:
    """Verify metamerism (dichromatic/monochromatic) and attenuation (anomalous) presets."""
    palette = generate_metameric_palette(
        deficiency, num_pairs=32, seed=42, preset=preset, inverse_mode=False
    )
    assert palette.size == 32
    assert palette.luminance_variance > 0.005

    sim_mode = deficiency_to_sim_mode(deficiency)
    sim_fg = simulate_vision_rgb(palette.fg_rgb, sim_mode).astype(np.float64)
    sim_bg = simulate_vision_rgb(palette.bg_rgb, sim_mode).astype(np.float64)

    trichromatic_dist = np.linalg.norm(
        palette.fg_rgb.astype(np.float64) - palette.bg_rgb.astype(np.float64),
        axis=1,
    )
    min_required = 48.0 if preset == PalettePreset.PASTEL else 65.0
    assert float(np.min(trichromatic_dist)) >= min_required

    if deficiency in (
        VisionDeficiency.PROTANOMALY,
        VisionDeficiency.DEUTERANOMALY,
        VisionDeficiency.TRITANOMALY,
    ):
        sim_dist = np.linalg.norm(sim_fg - sim_bg, axis=1)
        assert bool(np.all(sim_dist <= 0.42 * trichromatic_dist + 1e-6))
    else:
        max_sim_diff = int(np.max(np.abs(sim_fg.astype(np.int32) - sim_bg.astype(np.int32))))
        assert max_sim_diff <= 1


@pytest.mark.parametrize("deficiency", list(VisionDeficiency))
def test_inverse_mode_reveals_to_target_deficiency(
    deficiency: VisionDeficiency,
) -> None:
    """Verify inverse mode hides behind confusion noise and improves target deficiency SNR."""
    palette = generate_metameric_palette(
        deficiency, num_pairs=32, seed=42, inverse_mode=True
    )
    sim_mode = deficiency_to_sim_mode(deficiency)
    fg = palette.fg_rgb.astype(np.float64)
    bg = palette.bg_rgb.astype(np.float64)
    sim_fg = simulate_vision_rgb(palette.fg_rgb, sim_mode).astype(np.float64)
    sim_bg = simulate_vision_rgb(palette.bg_rgb, sim_mode).astype(np.float64)

    sim_dist = np.linalg.norm(sim_fg - sim_bg, axis=1)
    assert float(np.min(sim_dist)) >= 24.0

    norm_sig = float(np.linalg.norm(fg.mean(axis=0) - bg.mean(axis=0)))
    norm_noise = 0.5 * float(np.linalg.norm(fg.std(axis=0)) + np.linalg.norm(bg.std(axis=0)))
    sim_sig = float(np.linalg.norm(sim_fg.mean(axis=0) - sim_bg.mean(axis=0)))
    sim_noise = 0.5 * float(
        np.linalg.norm(sim_fg.std(axis=0)) + np.linalg.norm(sim_bg.std(axis=0))
    )
    assert (sim_sig / max(sim_noise, 1e-6)) > (norm_sig / max(norm_noise, 1e-6))


def test_fast_image_simulator_accuracy_and_speed() -> None:
    """Verify LUT simulator matches exact sRGB transform within +-1 and completes <50ms."""
    rng = np.random.default_rng(7)
    sample = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    sim = FastImageSimulator()
    sim.set_image(sample)

    for mode in VisionSimulationMode:
        t0 = time.perf_counter()
        fast_out = sim.simulate(mode)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 50.0
        exact_out = simulate_vision_rgb(sample, mode)
        max_err = int(np.max(np.abs(fast_out.astype(np.int32) - exact_out.astype(np.int32))))
        assert max_err <= 1


def test_rgb_to_cie_xy_bounds() -> None:
    """Verify CIE 1931 chromaticity conversion outputs valid (x, y) coordinates."""
    rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]], dtype=np.uint8)
    xy = rgb_to_cie_xy(rgb)
    assert xy.shape == (4, 2)
    assert abs(float(xy[3, 0]) - 0.3127) < 0.002
    assert abs(float(xy[3, 1]) - 0.3290) < 0.002


def test_invalid_palette_size_raises() -> None:
    """Reject tiny palettes unable to carry luminance variance."""
    with pytest.raises(ValidationError):
        generate_metameric_palette(VisionDeficiency.DEUTERANOPIA, num_pairs=2)

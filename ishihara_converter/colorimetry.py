"""
Module: colorimetry
Description: 8-profile vision simulation, LUT simulator, CIE xy, and palettes.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add 8 profiles, 4 presets, inverse mode, LUT simulator, CIE xy.
- 2026-12-10 [v2.1.1]: Recalibrate inverse-mode bimodal confusion noise for stronger camo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ishihara_converter.models import (
    PalettePreset,
    ValidationError,
    VisionDeficiency,
    VisionSimulationMode,
    deficiency_to_sim_mode,
)

_M_SRGB_TO_XYZ: NDArray[np.float64] = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)

# Hunt-Pointer-Estevez XYZ to LMS matrix normalized to D65.
_M_XYZ_TO_LMS: NDArray[np.float64] = np.array(
    [
        [0.38971, 0.68898, -0.07868],
        [-0.22981, 1.18340, 0.04641],
        [0.00000, 0.00000, 1.00000],
    ],
    dtype=np.float64,
)

_M_RGB_TO_LMS: NDArray[np.float64] = _M_XYZ_TO_LMS @ _M_SRGB_TO_XYZ
_M_LMS_TO_RGB: NDArray[np.float64] = np.linalg.inv(_M_RGB_TO_LMS)

_REC709_LUMA: NDArray[np.float64] = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
_BCM_LUMA: NDArray[np.float64] = np.array([0.06, 0.16, 0.78], dtype=np.float64)

_LUT_SIZE = 4096


def _solve_projection_matrix(axis: int, anchor_rgb: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solve Vienot/Brettel D65 dichromacy plane preserving white and anchor_rgb."""
    white_lms = _M_RGB_TO_LMS @ np.array([1.0, 1.0, 1.0], dtype=np.float64)
    anchor_lms = _M_RGB_TO_LMS @ anchor_rgb
    other = [idx for idx in (0, 1, 2) if idx != axis]
    coeff_matrix = np.array(
        [
            [white_lms[other[0]], white_lms[other[1]]],
            [anchor_lms[other[0]], anchor_lms[other[1]]],
        ],
        dtype=np.float64,
    )
    rhs = np.array([white_lms[axis], anchor_lms[axis]], dtype=np.float64)
    c0, c1 = np.linalg.solve(coeff_matrix, rhs)
    proj = np.eye(3, dtype=np.float64)
    proj[axis, :] = 0.0
    proj[axis, other[0]] = c0
    proj[axis, other[1]] = c1
    return proj


_T_PROTAN = _M_LMS_TO_RGB @ _solve_projection_matrix(0, np.array([0.0, 0.0, 1.0])) @ _M_RGB_TO_LMS
_T_DEUTAN = _M_LMS_TO_RGB @ _solve_projection_matrix(1, np.array([0.0, 0.0, 1.0])) @ _M_RGB_TO_LMS
_T_TRITAN = _M_LMS_TO_RGB @ _solve_projection_matrix(2, np.array([1.0, 0.0, 0.0])) @ _M_RGB_TO_LMS
_T_ACHROMAT = np.tile(_REC709_LUMA, (3, 1))
_T_BCM = np.tile(_BCM_LUMA, (3, 1))

_ANOMALY_SEVERITY = 0.65

_EYE3 = np.eye(3, dtype=np.float64)
_INV_SEV = 1.0 - _ANOMALY_SEVERITY

_LINEAR_SIM_MATRICES: dict[VisionSimulationMode, NDArray[np.float64]] = {
    VisionSimulationMode.NORMAL: _EYE3,
    VisionSimulationMode.PROTANOPIA: _T_PROTAN,
    VisionSimulationMode.DEUTERANOPIA: _T_DEUTAN,
    VisionSimulationMode.TRITANOPIA: _T_TRITAN,
    VisionSimulationMode.PROTANOMALY: _INV_SEV * _EYE3 + _ANOMALY_SEVERITY * _T_PROTAN,
    VisionSimulationMode.DEUTERANOMALY: _INV_SEV * _EYE3 + _ANOMALY_SEVERITY * _T_DEUTAN,
    VisionSimulationMode.TRITANOMALY: _INV_SEV * _EYE3 + _ANOMALY_SEVERITY * _T_TRITAN,
    VisionSimulationMode.ACHROMATOPSIA: _T_ACHROMAT,
    VisionSimulationMode.BLUE_CONE_MONOCHROMACY: _T_BCM,
}

_LINEAR_SIM_MATRICES_F32: dict[VisionSimulationMode, NDArray[np.float32]] = {
    mode: mat.astype(np.float32) for mode, mat in _LINEAR_SIM_MATRICES.items()
}


def srgb_to_linear(srgb: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert normalized sRGB values in [0, 1] to linear-light RGB."""
    clipped = np.clip(srgb, 0.0, 1.0)
    return np.where(
        clipped <= 0.04045,
        clipped / 12.92,
        np.power((clipped + 0.055) / 1.055, 2.4),
    )


def linear_to_srgb(linear: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert linear-light RGB values in [0, 1] to gamma-encoded sRGB."""
    clipped = np.clip(linear, 0.0, 1.0)
    return np.where(
        clipped <= 0.0031308,
        12.92 * clipped,
        1.055 * np.power(clipped, 1.0 / 2.4) - 0.055,
    )


def _build_srgb_to_lin_lut() -> NDArray[np.float32]:
    samples = np.arange(256, dtype=np.float64) / 255.0
    return srgb_to_linear(samples).astype(np.float32)


def _build_lin_to_srgb_lut() -> NDArray[np.uint8]:
    samples = np.linspace(0.0, 1.0, _LUT_SIZE, dtype=np.float64)
    return np.round(linear_to_srgb(samples) * 255.0).astype(np.uint8)


_SRGB_TO_LIN_LUT = _build_srgb_to_lin_lut()
_LIN_TO_SRGB_LUT = _build_lin_to_srgb_lut()


def simulate_vision_rgb(
    rgb_u8: NDArray[np.uint8],
    mode: VisionSimulationMode,
) -> NDArray[np.uint8]:
    """Simulate how an sRGB uint8 image or palette appears under any of the 9 vision modes."""
    if rgb_u8.ndim < 1 or rgb_u8.shape[-1] != 3:
        raise ValidationError(
            f"Expected RGB array with trailing dimension 3, got shape {rgb_u8.shape}"
        )
    if mode == VisionSimulationMode.NORMAL:
        return np.ascontiguousarray(rgb_u8)

    linear = srgb_to_linear(rgb_u8.astype(np.float64) / 255.0)
    sim_linear = linear @ _LINEAR_SIM_MATRICES[mode].T
    sim_srgb = linear_to_srgb(sim_linear)
    return np.round(np.clip(sim_srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def simulate_dichromacy_rgb(
    rgb_u8: NDArray[np.uint8],
    deficiency: VisionDeficiency,
) -> NDArray[np.uint8]:
    """Simulate how an sRGB uint8 image or palette appears for a clinical deficiency."""
    return simulate_vision_rgb(rgb_u8, deficiency_to_sim_mode(deficiency))


def rgb_to_cie_xy(rgb_u8: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Convert sRGB uint8 colors of shape (N, 3) to CIE 1931 (x, y) chromaticity."""
    if rgb_u8.ndim != 2 or rgb_u8.shape[1] != 3:
        raise ValidationError(
            f"Expected shape (N, 3) for rgb_to_cie_xy, got {rgb_u8.shape}"
        )
    if rgb_u8.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)

    linear = srgb_to_linear(rgb_u8.astype(np.float64) / 255.0)
    xyz = linear @ _M_SRGB_TO_XYZ.T
    denom = np.maximum(np.sum(xyz, axis=1, keepdims=True), 1e-6)
    xy = xyz[:, :2] / denom
    return xy.astype(np.float32)


class FastImageSimulator:
    """LUT-accelerated image simulator delivering sub-50ms hot-swap previews."""

    def __init__(self) -> None:
        self._rgb_u8: NDArray[np.uint8] | None = None
        self._linear_f32: NDArray[np.float32] | None = None

    def set_image(self, rgb_u8: NDArray[np.uint8]) -> None:
        """Cache pre-linearized float32 RGB pixels for instant hot-swapping."""
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
            raise ValidationError(
                f"Expected HxWx3 RGB image, got shape {rgb_u8.shape}"
            )
        self._rgb_u8 = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
        self._linear_f32 = _SRGB_TO_LIN_LUT[self._rgb_u8]

    def simulate(self, mode: VisionSimulationMode) -> NDArray[np.uint8]:
        """Run single-matrix linear transform + LUT quantization on cached image."""
        if self._rgb_u8 is None or self._linear_f32 is None:
            raise ValidationError("No image loaded in FastImageSimulator")
        if mode == VisionSimulationMode.NORMAL:
            return self._rgb_u8.copy()

        mat = _LINEAR_SIM_MATRICES_F32[mode]
        sim_lin = np.einsum("hwc,dc->hwd", self._linear_f32, mat)
        indices = np.clip(
            np.rint(sim_lin * float(_LUT_SIZE - 1)), 0, _LUT_SIZE - 1
        ).astype(np.int32)
        return _LIN_TO_SRGB_LUT[indices]


@dataclass(frozen=True)
class MetamericPalette:
    """Sorted pairs of foreground/background RGB colors along a confusion line."""

    deficiency: VisionDeficiency
    fg_rgb: NDArray[np.uint8]
    bg_rgb: NDArray[np.uint8]
    simulated_luminance: NDArray[np.float32]

    @property
    def size(self) -> int:
        """Return the number of metameric color pairs in the palette."""
        return int(self.fg_rgb.shape[0])

    @property
    def luminance_variance(self) -> float:
        """Return variance of simulated photopic luminance across palette pairs."""
        if self.simulated_luminance.size == 0:
            return 0.0
        return float(np.var(self.simulated_luminance))


def _confusion_vector_for_deficiency(
    deficiency: VisionDeficiency,
    preset: PalettePreset,
) -> NDArray[np.float64]:
    """Return the linear-RGB confusion direction vector for a clinical profile."""
    if deficiency in (VisionDeficiency.PROTANOPIA, VisionDeficiency.PROTANOMALY):
        return _M_LMS_TO_RGB[:, 0]
    if deficiency in (VisionDeficiency.DEUTERANOPIA, VisionDeficiency.DEUTERANOMALY):
        return _M_LMS_TO_RGB[:, 1]
    if deficiency in (VisionDeficiency.TRITANOPIA, VisionDeficiency.TRITANOMALY):
        return _M_LMS_TO_RGB[:, 2]
    if deficiency == VisionDeficiency.BLUE_CONE_MONOCHROMACY:
        vec = np.array([-0.16, 0.06, 0.0], dtype=np.float64)
        return vec / np.linalg.norm(vec)

    # Achromatopsia: isoluminant plane orthogonal to Rec.709 luminance.
    e1 = np.array([0.7152, -0.2126, 0.0], dtype=np.float64)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(_REC709_LUMA, e1)
    e2 /= np.linalg.norm(e2)
    angle_map = {
        PalettePreset.CLASSIC_MEDICAL: 0.15,
        PalettePreset.HIGH_CONTRAST: 0.45,
        PalettePreset.PASTEL: 0.95,
        PalettePreset.CYBERPUNK: 1.85,
    }
    theta = angle_map[preset]
    return np.cos(theta) * e1 + np.sin(theta) * e2


def _orthogonal_visible_vector(deficiency: VisionDeficiency) -> NDArray[np.float64]:
    """Return a color/luminance direction visible to the deficient observer for inverse mode."""
    if deficiency in (
        VisionDeficiency.PROTANOPIA,
        VisionDeficiency.PROTANOMALY,
        VisionDeficiency.DEUTERANOPIA,
        VisionDeficiency.DEUTERANOMALY,
    ):
        vec = _M_LMS_TO_RGB[:, 2]
        return vec / np.linalg.norm(vec)
    if deficiency in (VisionDeficiency.TRITANOPIA, VisionDeficiency.TRITANOMALY):
        vec = _M_LMS_TO_RGB[:, 0] - _M_LMS_TO_RGB[:, 1]
        return vec / np.linalg.norm(vec)
    if deficiency == VisionDeficiency.BLUE_CONE_MONOCHROMACY:
        vec = np.array([0.12, 0.12, 0.98], dtype=np.float64)
        return vec / np.linalg.norm(vec)
    vec = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    return vec / np.linalg.norm(vec)


def _preset_params(preset: PalettePreset) -> tuple[float, float, float, float, float]:
    """Return (lum_min, lum_span, sat_margin_lo, sat_margin_hi, min_norm_dist) for preset."""
    if preset == PalettePreset.CLASSIC_MEDICAL:
        return (0.10, 0.56, 0.06, 0.22, 65.0)
    if preset == PalettePreset.HIGH_CONTRAST:
        return (0.08, 0.64, 0.02, 0.08, 90.0)
    if preset == PalettePreset.PASTEL:
        return (0.34, 0.46, 0.18, 0.34, 48.0)
    return (0.09, 0.62, 0.01, 0.07, 85.0)


def _sample_anchor_rgb(
    deficiency: VisionDeficiency,
    preset: PalettePreset,
    rng: np.random.Generator,
    lum_target: float,
) -> NDArray[np.float64]:
    """Sample a linear RGB anchor biased toward the chosen preset aesthetic."""
    if preset == PalettePreset.CYBERPUNK:
        blue_hi = 0.78 if deficiency != VisionDeficiency.TRITANOPIA else 0.62
        red = float(np.clip(lum_target * rng.uniform(0.65, 1.35), 0.06, 0.80))
        green = float(np.clip(lum_target * rng.uniform(0.50, 1.25), 0.05, 0.78))
        blue = float(np.clip(lum_target * rng.uniform(0.70, 1.45), 0.12, blue_hi))
        return np.array([red, green, blue], dtype=np.float64)

    if preset == PalettePreset.PASTEL:
        red = float(np.clip(lum_target * rng.uniform(0.85, 1.15), 0.24, 0.82))
        green = float(np.clip(lum_target * rng.uniform(0.85, 1.15), 0.24, 0.82))
        blue = float(np.clip(lum_target * rng.uniform(0.72, 1.08), 0.20, 0.76))
        return np.array([red, green, blue], dtype=np.float64)

    if deficiency in (
        VisionDeficiency.DEUTERANOPIA,
        VisionDeficiency.DEUTERANOMALY,
        VisionDeficiency.PROTANOPIA,
        VisionDeficiency.PROTANOMALY,
    ):
        red = float(np.clip(lum_target * rng.uniform(0.72, 1.25), 0.06, 0.78))
        green = float(np.clip(lum_target * rng.uniform(0.70, 1.18), 0.06, 0.78))
        blue_cap = 0.42 if preset == PalettePreset.HIGH_CONTRAST else 0.30
        blue = float(np.clip(lum_target * rng.uniform(0.25, 0.68), 0.03, blue_cap))
        return np.array([red, green, blue], dtype=np.float64)

    red = float(np.clip(lum_target * rng.uniform(0.82, 1.25), 0.08, 0.78))
    green = float(np.clip(lum_target * rng.uniform(0.72, 1.15), 0.08, 0.74))
    blue = float(np.clip(lum_target * rng.uniform(0.55, 1.05), 0.06, 0.66))
    return np.array([red, green, blue], dtype=np.float64)


def _ray_gamut_bounds(
    base: NDArray[np.float64],
    direction: NDArray[np.float64],
    low_bound: float = 0.02,
    high_bound: float = 0.96,
) -> tuple[float, float]:
    """Compute exact [t_min, t_max] keeping base + t * direction in [low_bound, high_bound]^3."""
    t_min = -1e9
    t_max = 1e9
    for channel in range(3):
        slope = float(direction[channel])
        if abs(slope) < 1e-9:
            if base[channel] < low_bound or base[channel] > high_bound:
                return (1.0, -1.0)
            continue
        t1 = (low_bound - float(base[channel])) / slope
        t2 = (high_bound - float(base[channel])) / slope
        t_min = max(t_min, min(t1, t2))
        t_max = min(t_max, max(t1, t2))
    return (t_min, t_max)


def _pair_direction_signs(deficiency: VisionDeficiency) -> tuple[float, float]:
    """Return (fg_sign, bg_sign) along the confusion vector."""
    if deficiency in (VisionDeficiency.DEUTERANOPIA, VisionDeficiency.DEUTERANOMALY):
        return (-1.0, 1.0)
    if deficiency in (VisionDeficiency.PROTANOPIA, VisionDeficiency.PROTANOMALY):
        return (1.0, -1.0)
    return (-1.0, 1.0)


def _is_anomalous(deficiency: VisionDeficiency) -> bool:
    return deficiency in (
        VisionDeficiency.PROTANOMALY,
        VisionDeficiency.DEUTERANOMALY,
        VisionDeficiency.TRITANOMALY,
    )


def generate_metameric_palette(
    deficiency: VisionDeficiency,
    num_pairs: int = 32,
    seed: int = 42,
    preset: PalettePreset = PalettePreset.CLASSIC_MEDICAL,
    inverse_mode: bool = False,
) -> MetamericPalette:
    """Generate stratified color pairs along confusion or inverse camouflage axes."""
    if num_pairs < 4:
        raise ValidationError(f"num_pairs must be >= 4, got {num_pairs}")

    rng = np.random.default_rng(seed)
    confusion_vec = _confusion_vector_for_deficiency(deficiency, preset)
    orth_vec = _orthogonal_visible_vector(deficiency)
    fg_sign, bg_sign = _pair_direction_signs(deficiency)
    sim_mode = deficiency_to_sim_mode(deficiency)
    anomalous = _is_anomalous(deficiency)

    lum_min, lum_span, margin_lo, margin_hi, min_norm_dist = _preset_params(preset)

    candidates: list[tuple[NDArray[np.uint8], NDArray[np.uint8], float]] = []
    target_pool = max(num_pairs * 12, 240)
    max_attempts = target_pool * 35

    for attempt in range(max_attempts):
        if len(candidates) >= target_pool:
            break
        stratum_frac = (attempt % num_pairs + rng.uniform(0.05, 0.95)) / float(num_pairs)
        lum_target = lum_min + lum_span * stratum_frac
        base = _sample_anchor_rgb(deficiency, preset, rng, lum_target)

        if inverse_mode:
            orth_step = rng.uniform(0.055, 0.095)
            base_fg = base + orth_step * orth_vec
            base_bg = base - orth_step * orth_vec
            fg_lo, fg_hi = _ray_gamut_bounds(base_fg, confusion_vec)
            bg_lo, bg_hi = _ray_gamut_bounds(base_bg, confusion_vec)
            if fg_hi - fg_lo < 0.06 or bg_hi - bg_lo < 0.06:
                continue

            # Sample bimodal confusion-axis extremes so chromatic noise masks the subtle cue.
            fg_frac = (
                rng.uniform(0.02, 0.16)
                if rng.random() < 0.5
                else rng.uniform(0.84, 0.98)
            )
            bg_frac = (
                rng.uniform(0.02, 0.16)
                if rng.random() < 0.5
                else rng.uniform(0.84, 0.98)
            )
            t_fg = fg_lo + fg_frac * (fg_hi - fg_lo)
            t_bg = bg_lo + bg_frac * (bg_hi - bg_lo)
            lin_fg = base_fg + t_fg * confusion_vec
            lin_bg = base_bg + t_bg * confusion_vec

            fg_u8 = np.round(linear_to_srgb(lin_fg) * 255.0).astype(np.uint8)
            bg_u8 = np.round(linear_to_srgb(lin_bg) * 255.0).astype(np.uint8)

            pair_arr = np.stack([fg_u8, bg_u8], axis=0)
            sim_pair = simulate_vision_rgb(pair_arr, sim_mode)
            sim_dist = float(
                np.linalg.norm(sim_pair[0].astype(np.float64) - sim_pair[1].astype(np.float64))
            )
            if sim_dist < 24.0:
                continue

            sim_lin = srgb_to_linear(sim_pair.astype(np.float64) / 255.0)
            sim_luma = float(0.5 * (sim_lin[0] @ _REC709_LUMA + sim_lin[1] @ _REC709_LUMA))
            candidates.append((fg_u8, bg_u8, sim_luma))
            continue

        t_lo, t_hi = _ray_gamut_bounds(base, confusion_vec)
        span = t_hi - t_lo
        if span < 0.06:
            continue

        margin = rng.uniform(margin_lo, margin_hi) * span
        t_low = t_lo + margin
        t_high = t_hi - margin
        if t_high <= t_low:
            continue

        lin_fg = base + (t_low if fg_sign < 0 else t_high) * confusion_vec
        lin_bg = base + (t_low if bg_sign < 0 else t_high) * confusion_vec

        fg_u8 = np.round(linear_to_srgb(lin_fg) * 255.0).astype(np.uint8)
        bg_u8 = np.round(linear_to_srgb(lin_bg) * 255.0).astype(np.uint8)

        trichromatic_dist = float(
            np.linalg.norm(fg_u8.astype(np.float64) - bg_u8.astype(np.float64))
        )
        if trichromatic_dist < min_norm_dist:
            continue

        pair_arr = np.stack([fg_u8, bg_u8], axis=0)
        sim_pair = simulate_vision_rgb(pair_arr, sim_mode)
        if anomalous:
            sim_dist = float(
                np.linalg.norm(sim_pair[0].astype(np.float64) - sim_pair[1].astype(np.float64))
            )
            if sim_dist > 0.42 * trichromatic_dist:
                continue
        else:
            max_sim_diff = int(
                np.max(np.abs(sim_pair[0].astype(np.int32) - sim_pair[1].astype(np.int32)))
            )
            if max_sim_diff > 1:
                continue

        sim_lin = srgb_to_linear(sim_pair.astype(np.float64) / 255.0)
        sim_luma = float(0.5 * (sim_lin[0] @ _REC709_LUMA + sim_lin[1] @ _REC709_LUMA))
        candidates.append((fg_u8, bg_u8, sim_luma))

    if len(candidates) < num_pairs:
        raise RuntimeError(
            f"Unable to synthesize {num_pairs} pairs for {deficiency.value} "
            f"(preset={preset.value}, inverse={inverse_mode}); generated {len(candidates)}"
        )

    candidates.sort(key=lambda item: item[2])
    indices = np.linspace(0, len(candidates) - 1, num=num_pairs, dtype=int)
    selected = [candidates[int(idx)] for idx in indices]

    fg_arr = np.stack([item[0] for item in selected], axis=0).astype(np.uint8)
    bg_arr = np.stack([item[1] for item in selected], axis=0).astype(np.uint8)
    luma_arr = np.array([item[2] for item in selected], dtype=np.float32)

    return MetamericPalette(
        deficiency=deficiency,
        fg_rgb=fg_arr,
        bg_rgb=bg_arr,
        simulated_luminance=luma_arr,
    )

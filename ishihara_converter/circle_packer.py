"""
Module: circle_packer
Description: Deterministic spatial-hash circle packing with jitter phases and Bayer dithering.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add jitter phases, Bayer dither thresholds, and gap tracking.
"""

from __future__ import annotations

import math

import numpy as np

from ishihara_converter.models import CircleMesh, ValidationError

# Normalized 4x4 Bayer ordered-dither threshold matrix in (0, 1).
_BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    + 0.5
) / 16.0


def _compute_tier_caps(min_radius: int, max_radius: int, num_tiers: int = 5) -> list[int]:
    """Build descending integer radius caps for multi-scale circle packing."""
    if min_radius == max_radius:
        return [min_radius]
    raw_caps = np.linspace(max_radius, min_radius, num_tiers)
    caps: list[int] = []
    for val in raw_caps:
        cap = int(round(float(val)))
        if not caps or cap != caps[-1]:
            caps.append(cap)
    if caps[-1] != min_radius:
        caps.append(min_radius)
    return caps


def _generate_jittered_fill_candidates(
    center: float,
    plate_radius: float,
    min_radius: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate shuffled jittered lattice points inside the circular mask to fill small gaps."""
    step = max(2.5, float(min_radius) * 1.35)
    span = plate_radius - float(min_radius)
    coords = np.arange(center - span, center + span + 0.5 * step, step, dtype=np.float64)
    gx, gy = np.meshgrid(coords, coords)
    flat_x = gx.ravel() + rng.uniform(-0.45 * step, 0.45 * step, size=gx.size)
    flat_y = gy.ravel() + rng.uniform(-0.45 * step, 0.45 * step, size=gy.size)
    dist = np.hypot(flat_x - center, flat_y - center)
    inside = dist <= span
    fx = np.rint(flat_x[inside]).astype(np.int32)
    fy = np.rint(flat_y[inside]).astype(np.int32)
    order = rng.permutation(fx.shape[0])
    return fx[order], fy[order]


def pack_circles(
    size: int,
    min_radius: int,
    max_radius: int,
    density: float,
    palette_size: int,
    seed: int = 42,
) -> CircleMesh:
    """Pack non-overlapping multi-scale circles inside a centered circular mask."""
    if size < 128 or size % 2 != 0:
        raise ValidationError(f"size must be an even integer >= 128, got {size}")
    if min_radius < 2 or max_radius < min_radius:
        raise ValidationError(
            f"Invalid radius bounds: min_radius={min_radius}, max_radius={max_radius}"
        )
    if not 0.1 <= density <= 1.0:
        raise ValidationError(f"density must be in [0.1, 1.0], got {density}")
    if palette_size < 4:
        raise ValidationError(f"palette_size must be >= 4, got {palette_size}")

    rng = np.random.default_rng(seed)
    center = size * 0.5
    plate_radius = size * 0.48
    gap_px = max(1.0, 4.5 - 3.3 * density)

    cell_size = max(4.0, 2.0 * float(max_radius) + gap_px)
    grid: dict[tuple[int, int], list[int]] = {}

    px: list[int] = []
    py: list[int] = []
    pr: list[int] = []

    plate_area = math.pi * (plate_radius ** 2)
    target_area = plate_area * (0.14 + 0.54 * density)
    covered_area = 0.0

    def _try_place(
        ix: int,
        iy: int,
        tier_cap: int,
        jitter_ratio: float,
        maximize_radius: bool,
    ) -> float:
        d_center = math.hypot(ix - center, iy - center)
        r_avail = min(tier_cap, int(math.floor(plate_radius - d_center)))
        if r_avail < min_radius:
            return 0.0

        gx = int(ix // cell_size)
        gy = int(iy // cell_size)
        for nx in (gx - 1, gx, gx + 1):
            for ny in (gy - 1, gy, gy + 1):
                bucket = grid.get((nx, ny))
                if not bucket:
                    continue
                for other_idx in bucket:
                    dist = math.hypot(ix - px[other_idx], iy - py[other_idx])
                    allowed = int(math.floor(dist - pr[other_idx] - gap_px))
                    if allowed < min_radius:
                        return 0.0
                    if allowed < r_avail:
                        r_avail = allowed

        if maximize_radius or r_avail == min_radius:
            chosen_r = r_avail
        else:
            low_r = max(min_radius, int(math.floor(r_avail * jitter_ratio)))
            chosen_r = min(r_avail, max(min_radius, low_r))

        dot_id = len(px)
        px.append(ix)
        py.append(iy)
        pr.append(chosen_r)
        grid.setdefault((gx, gy), []).append(dot_id)
        return math.pi * (chosen_r ** 2)

    tier_caps = _compute_tier_caps(min_radius, max_radius, num_tiers=5)
    base_attempts = int((plate_area / (math.pi * (min_radius ** 2))) * (1.2 + 3.0 * density))
    attempts_per_tier = max(400, base_attempts // len(tier_caps))

    for tier_idx, tier_cap in enumerate(tier_caps):
        if covered_area >= target_area:
            break
        is_final_tier = tier_idx == len(tier_caps) - 1
        tier_attempts = int(attempts_per_tier * (1.3 if is_final_tier else 1.0))
        max_spawn_r = max(1.0, plate_radius - float(min_radius))

        angles = rng.uniform(0.0, 2.0 * math.pi, size=tier_attempts)
        radial = max_spawn_r * np.sqrt(rng.uniform(0.0, 1.0, size=tier_attempts))
        cand_x = np.rint(center + radial * np.cos(angles)).astype(np.int32)
        cand_y = np.rint(center + radial * np.sin(angles)).astype(np.int32)
        tier_jitters = rng.uniform(0.68, 1.0, size=tier_attempts)

        for idx in range(tier_attempts):
            if covered_area >= target_area:
                break
            covered_area += _try_place(
                int(cand_x[idx]),
                int(cand_y[idx]),
                tier_cap,
                float(tier_jitters[idx]),
                maximize_radius=is_final_tier,
            )

    if covered_area < target_area:
        fill_x, fill_y = _generate_jittered_fill_candidates(
            center, plate_radius, min_radius, rng
        )
        mid_cap = max(min_radius, (min_radius + max_radius) // 2)
        for idx in range(fill_x.shape[0]):
            if covered_area >= target_area:
                break
            covered_area += _try_place(
                int(fill_x[idx]),
                int(fill_y[idx]),
                mid_cap,
                1.0,
                maximize_radius=True,
            )

    num_dots = len(px)
    bg_palette_idx = rng.integers(0, palette_size, size=num_dots, dtype=np.int32)
    min_shift = max(1, palette_size // 3)
    max_shift = max(min_shift + 1, (2 * palette_size) // 3)
    shifts = rng.integers(min_shift, max_shift + 1, size=num_dots, dtype=np.int32)
    fg_palette_idx = ((bg_palette_idx + shifts) % palette_size).astype(np.int32)

    centers_x = np.array(px, dtype=np.int32)
    centers_y = np.array(py, dtype=np.int32)
    radii = np.array(pr, dtype=np.int32)

    jitter_phase_x = rng.uniform(0.0, 2.0 * math.pi, size=num_dots).astype(np.float32)
    jitter_phase_y = rng.uniform(0.0, 2.0 * math.pi, size=num_dots).astype(np.float32)
    jitter_phase_r = rng.uniform(0.0, 2.0 * math.pi, size=num_dots).astype(np.float32)

    dither_step = max(4, int(round(0.9 * (min_radius + max_radius))))
    bayer_x = (centers_x // dither_step) % 4
    bayer_y = (centers_y // dither_step) % 4
    dither_threshold = _BAYER_4X4[bayer_y, bayer_x].astype(np.float32)

    return CircleMesh(
        centers_x=centers_x,
        centers_y=centers_y,
        radii=radii,
        size=size,
        plate_radius=plate_radius,
        bg_palette_idx=bg_palette_idx,
        fg_palette_idx=fg_palette_idx,
        jitter_phase_x=jitter_phase_x,
        jitter_phase_y=jitter_phase_y,
        jitter_phase_r=jitter_phase_r,
        dither_threshold=dither_threshold,
        min_gap_px=gap_px,
    )

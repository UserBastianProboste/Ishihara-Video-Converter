"""
Module: test_circle_packer
Description: Unit tests for non-overlapping circle packing and palette index coupling.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
"""

from __future__ import annotations

import numpy as np
import pytest

from ishihara_converter.circle_packer import pack_circles
from ishihara_converter.models import ValidationError


def test_circle_packing_no_overlap_and_mask_containment() -> None:
    """Ensure every dot fits strictly inside the circular plate without overlapping."""
    size = 480
    min_r = 4
    max_r = 12
    mesh = pack_circles(
        size=size,
        min_radius=min_r,
        max_radius=max_r,
        density=0.80,
        palette_size=32,
        seed=123,
    )
    assert mesh.dot_count > 100
    assert int(np.min(mesh.radii)) >= min_r
    assert int(np.max(mesh.radii)) <= max_r

    center = size * 0.5
    edge_dist = np.hypot(mesh.centers_x - center, mesh.centers_y - center) + mesh.radii
    assert float(np.max(edge_dist)) <= mesh.plate_radius + 1e-6

    dx = mesh.centers_x[:, None].astype(np.float64) - mesh.centers_x[None, :].astype(
        np.float64
    )
    dy = mesh.centers_y[:, None].astype(np.float64) - mesh.centers_y[None, :].astype(
        np.float64
    )
    dist = np.hypot(dx, dy)
    np.fill_diagonal(dist, 1e9)
    r_sum = mesh.radii[:, None].astype(np.float64) + mesh.radii[None, :].astype(np.float64)
    assert bool(np.all(dist >= r_sum - 1e-6))

    assert bool(np.all(mesh.fg_palette_idx != mesh.bg_palette_idx))


def test_circle_packing_deterministic_reproducibility() -> None:
    """Identical seeds must produce bit-identical meshes across invocations."""
    mesh_a = pack_circles(
        size=320, min_radius=4, max_radius=10, density=0.7, palette_size=32, seed=99
    )
    mesh_b = pack_circles(
        size=320, min_radius=4, max_radius=10, density=0.7, palette_size=32, seed=99
    )
    assert np.array_equal(mesh_a.centers_x, mesh_b.centers_x)
    assert np.array_equal(mesh_a.centers_y, mesh_b.centers_y)
    assert np.array_equal(mesh_a.radii, mesh_b.radii)
    assert np.array_equal(mesh_a.bg_palette_idx, mesh_b.bg_palette_idx)
    assert np.array_equal(mesh_a.fg_palette_idx, mesh_b.fg_palette_idx)


def test_circle_packing_rejects_invalid_arguments() -> None:
    """Validate size, radii, and density invariants."""
    with pytest.raises(ValidationError):
        pack_circles(size=321, min_radius=4, max_radius=10, density=0.8, palette_size=32)
    with pytest.raises(ValidationError):
        pack_circles(size=320, min_radius=12, max_radius=8, density=0.8, palette_size=32)
    with pytest.raises(ValidationError):
        pack_circles(size=320, min_radius=4, max_radius=10, density=1.5, palette_size=32)


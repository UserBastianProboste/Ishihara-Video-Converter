"""
Module: static_export
Description: High-resolution PNG and vector SVG static Ishihara plate exporters.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v2.0.0]: Initial implementation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ishihara_converter.models import BackgroundMode
from ishihara_converter.renderer import IshiharaRenderer


def export_static_png(
    renderer: IshiharaRenderer,
    frame_bgr: NDArray[np.uint8],
    output_path: Path,
    *,
    simulate_deficiency: bool = False,
    frame_index: int = 0,
) -> Path:
    """Render and save the active frame as a high-resolution PNG plate."""
    resolved = output_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    use_bgra = renderer.config.background == BackgroundMode.TRANSPARENT
    rendered = renderer.render_frame(
        frame_bgr,
        simulate_deficiency=simulate_deficiency,
        return_bgra=use_bgra,
        frame_index=frame_index,
    )
    if use_bgra:
        rgba = rendered[:, :, [2, 1, 0, 3]]
        Image.fromarray(rgba, mode="RGBA").save(resolved, format="PNG")
    else:
        rgb = rendered[:, :, ::-1]
        Image.fromarray(rgb, mode="RGB").save(resolved, format="PNG")
    return resolved


def export_static_svg(
    renderer: IshiharaRenderer,
    frame_bgr: NDArray[np.uint8],
    output_path: Path,
    *,
    simulate_deficiency: bool = False,
    frame_index: int = 0,
) -> Path:
    """Render and save the active frame as a clean vector SVG Ishihara plate."""
    resolved = output_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)

    _, xs, ys, rs, dot_rgb = renderer.render_plate_details(
        frame_bgr,
        simulate_deficiency=simulate_deficiency,
        frame_index=frame_index,
    )
    size = renderer.config.output_size
    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
        ),
    ]
    if renderer.config.background == BackgroundMode.BLACK:
        lines.append(f'  <rect width="{size}" height="{size}" fill="#000000"/>')
    elif renderer.config.background == BackgroundMode.WHITE:
        lines.append(f'  <rect width="{size}" height="{size}" fill="#ffffff"/>')

    for idx in range(xs.shape[0]):
        red, green, blue = int(dot_rgb[idx, 0]), int(dot_rgb[idx, 1]), int(dot_rgb[idx, 2])
        lines.append(
            f'  <circle cx="{int(xs[idx])}" cy="{int(ys[idx])}" r="{int(rs[idx])}" '
            f'fill="#{red:02x}{green:02x}{blue:02x}"/>'
        )
    lines.append("</svg>")
    resolved.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return resolved


"""
Module: presets
Description: JSON serialization and strict schema validation for encoder presets.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v2.0.0]: Initial implementation.
- 2026-12-10 [v2.1.0]: Persist optional showcase_pip_mode field in export section.
"""

from __future__ import annotations

import json
from pathlib import Path

from ishihara_converter.models import (
    BackgroundMode,
    OutputFormat,
    PalettePreset,
    PresetPayload,
    RenderConfig,
    ValidationError,
    VisionDeficiency,
    VisionSimulationMode,
)

_SCHEMA_VERSION = 2


def save_preset(path: Path, payload: PresetPayload) -> Path:
    """Serialize a validated PresetPayload to a formatted JSON file."""
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    render = payload.render
    data: dict[str, object] = {
        "schema_version": _SCHEMA_VERSION,
        "render": {
            "deficiency": render.deficiency.value,
            "palette_preset": render.palette_preset.value,
            "inverse_mode": render.inverse_mode,
            "min_radius": render.min_radius,
            "max_radius": render.max_radius,
            "density": render.density,
            "jitter_strength": render.jitter_strength,
            "dithering": render.dithering,
            "background": render.background.value,
            "output_size": render.output_size,
            "threshold": render.threshold,
            "invert_mask": render.invert_mask,
            "seed": render.seed,
        },
        "export": {
            "output_format": payload.output_format.value,
            "keep_audio": payload.keep_audio,
            "showcase_mode": payload.showcase_mode,
            "showcase_pip_mode": (
                payload.showcase_pip_mode.value
                if payload.showcase_pip_mode is not None
                else None
            ),
        },
    }
    resolved.write_text(
        json.dumps(data, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return resolved


def load_preset(path: Path) -> PresetPayload:
    """Load and strictly validate a PresetPayload from a JSON file."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValidationError(f"Preset file not found: {resolved}")
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Malformed JSON in preset {resolved}: {exc.msg}") from exc

    if not isinstance(raw, dict):
        raise ValidationError("Preset root must be a JSON object")

    raw_render = raw.get("render")
    raw_export = raw.get("export", {})
    if not isinstance(raw_render, dict):
        raise ValidationError("Preset is missing valid 'render' object")
    if not isinstance(raw_export, dict):
        raise ValidationError("Preset field 'export' must be a JSON object")

    try:
        deficiency = VisionDeficiency(str(raw_render["deficiency"]))
        palette_preset = PalettePreset(
            str(raw_render.get("palette_preset", PalettePreset.CLASSIC_MEDICAL.value))
        )
        background = BackgroundMode(str(raw_render["background"]))
        output_format = OutputFormat(
            str(raw_export.get("output_format", OutputFormat.MP4.value))
        )
        raw_pip = raw_export.get("showcase_pip_mode")
        showcase_pip_mode = (
            VisionSimulationMode(str(raw_pip)) if raw_pip is not None else None
        )
        render_cfg = RenderConfig(
            deficiency=deficiency,
            min_radius=int(raw_render["min_radius"]),
            max_radius=int(raw_render["max_radius"]),
            density=float(raw_render["density"]),
            background=background,
            output_size=int(raw_render["output_size"]),
            threshold=int(raw_render["threshold"]),
            invert_mask=bool(raw_render.get("invert_mask", False)),
            seed=int(raw_render["seed"]),
            palette_preset=palette_preset,
            inverse_mode=bool(raw_render.get("inverse_mode", False)),
            jitter_strength=float(raw_render.get("jitter_strength", 0.0)),
            dithering=bool(raw_render.get("dithering", False)),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError(f"Invalid preset configuration: {exc}") from exc

    return PresetPayload(
        render=render_cfg,
        output_format=output_format,
        keep_audio=bool(raw_export.get("keep_audio", True)),
        showcase_mode=bool(raw_export.get("showcase_mode", False)),
        showcase_pip_mode=showcase_pip_mode,
    )

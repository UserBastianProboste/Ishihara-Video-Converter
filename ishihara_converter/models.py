"""
Module: models
Description: Typed domain models, clinical vision taxonomy, and fail-fast validation.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add 8 vision profiles, presets, jitter, dithering, and showcase models.
- 2026-12-10 [v2.1.0]: Add showcase display/PiP simulation mode configuration and HUD labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


class ValidationError(ValueError):
    """Raised when user inputs, configuration, or parameters fail validation."""


class ExportError(RuntimeError):
    """Raised when video decoding or FFmpeg export fails."""


class VisionCategory(str, Enum):
    """Clinical taxonomy categories for color vision deficiencies."""

    ANOMALOUS_TRICHROMACY = "anomalous_trichromacy"
    DICHROMATIC = "dichromatic"
    MONOCHROMATIC = "monochromatic"


class VisionDeficiency(str, Enum):
    """Supported 8 clinical color vision deficiency profiles."""

    PROTANOMALY = "protanomaly"
    DEUTERANOMALY = "deuteranomaly"
    TRITANOMALY = "tritanomaly"
    PROTANOPIA = "protanopia"
    DEUTERANOPIA = "deuteranopia"
    TRITANOPIA = "tritanopia"
    ACHROMATOPSIA = "achromatopsia"
    BLUE_CONE_MONOCHROMACY = "blue_cone_monochromacy"


class VisionSimulationMode(str, Enum):
    """Simulation modes including normal trichromatic vision and all 8 profiles."""

    NORMAL = "normal"
    PROTANOMALY = "protanomaly"
    DEUTERANOMALY = "deuteranomaly"
    TRITANOMALY = "tritanomaly"
    PROTANOPIA = "protanopia"
    DEUTERANOPIA = "deuteranopia"
    TRITANOPIA = "tritanopia"
    ACHROMATOPSIA = "achromatopsia"
    BLUE_CONE_MONOCHROMACY = "blue_cone_monochromacy"


VISION_CATEGORIES_MAP: dict[VisionCategory, tuple[VisionDeficiency, ...]] = {
    VisionCategory.ANOMALOUS_TRICHROMACY: (
        VisionDeficiency.PROTANOMALY,
        VisionDeficiency.DEUTERANOMALY,
        VisionDeficiency.TRITANOMALY,
    ),
    VisionCategory.DICHROMATIC: (
        VisionDeficiency.PROTANOPIA,
        VisionDeficiency.DEUTERANOPIA,
        VisionDeficiency.TRITANOPIA,
    ),
    VisionCategory.MONOCHROMATIC: (
        VisionDeficiency.ACHROMATOPSIA,
        VisionDeficiency.BLUE_CONE_MONOCHROMACY,
    ),
}

VISION_AXIS_LABELS: dict[VisionDeficiency, str] = {
    VisionDeficiency.PROTANOMALY: "PROTANOMALY // SHIFTED L-CONE AXIS",
    VisionDeficiency.DEUTERANOMALY: "DEUTERANOMALY // SHIFTED M-CONE AXIS",
    VisionDeficiency.TRITANOMALY: "TRITANOMALY // SHIFTED S-CONE AXIS",
    VisionDeficiency.PROTANOPIA: "PROTANOPIA // L-CONE CONFUSION AXIS",
    VisionDeficiency.DEUTERANOPIA: "DEUTERANOPIA // M-CONE CONFUSION AXIS",
    VisionDeficiency.TRITANOPIA: "TRITANOPIA // S-CONE CONFUSION AXIS",
    VisionDeficiency.ACHROMATOPSIA: "ACHROMATOPSIA // ROD LUMINANCE AXIS",
    VisionDeficiency.BLUE_CONE_MONOCHROMACY: "BLUE CONE MONO // S-CONE + ROD AXIS",
}

VISION_SHORT_LABELS: dict[VisionSimulationMode, str] = {
    VisionSimulationMode.NORMAL: "NORMAL VISION",
    VisionSimulationMode.PROTANOMALY: "PROTANOMALY",
    VisionSimulationMode.DEUTERANOMALY: "DEUTERANOMALY",
    VisionSimulationMode.TRITANOMALY: "TRITANOMALY",
    VisionSimulationMode.PROTANOPIA: "PROTANOPIA",
    VisionSimulationMode.DEUTERANOPIA: "DEUTERANOPIA",
    VisionSimulationMode.TRITANOPIA: "TRITANOPIA",
    VisionSimulationMode.ACHROMATOPSIA: "ACHROMATOPSIA",
    VisionSimulationMode.BLUE_CONE_MONOCHROMACY: "BLUE CONE MONO",
}


def deficiency_to_sim_mode(deficiency: VisionDeficiency) -> VisionSimulationMode:
    """Convert a VisionDeficiency enum into its corresponding VisionSimulationMode."""
    return VisionSimulationMode(deficiency.value)


class PalettePreset(str, Enum):
    """Calibrated aesthetic color presets along clinical confusion lines."""

    CLASSIC_MEDICAL = "classic_medical"
    HIGH_CONTRAST = "high_contrast"
    PASTEL = "pastel"
    CYBERPUNK = "cyberpunk"


class BackgroundMode(str, Enum):
    """Background fill outside the circular Ishihara plate and gaps."""

    BLACK = "black"
    WHITE = "white"
    TRANSPARENT = "transparent"


class OutputFormat(str, Enum):
    """Supported video export container and codec presets."""

    MP4 = "mp4"
    WEBM = "webm"
    GIF = "gif"


@dataclass(frozen=True)
class VideoMetadata:
    """Probed geometric and timing metadata for a source video file."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValidationError("Video dimensions must be positive integers")
        if self.fps <= 0.0:
            raise ValidationError("Video FPS must be positive")
        if self.frame_count <= 0:
            raise ValidationError("Video frame_count must be positive")
        if self.duration_sec <= 0.0:
            raise ValidationError("Video duration_sec must be positive")


@dataclass(frozen=True)
class RenderConfig:
    """Parameters governing Ishihara plate geometry, packing, and colorimetry."""

    deficiency: VisionDeficiency = VisionDeficiency.DEUTERANOPIA
    min_radius: int = 5
    max_radius: int = 14
    density: float = 0.80
    background: BackgroundMode = BackgroundMode.BLACK
    output_size: int = 640
    threshold: int = 128
    invert_mask: bool = False
    seed: int = 42
    palette_preset: PalettePreset = PalettePreset.CLASSIC_MEDICAL
    inverse_mode: bool = False
    jitter_strength: float = 0.0
    dithering: bool = False

    def __post_init__(self) -> None:
        if self.output_size < 128 or self.output_size % 2 != 0:
            raise ValidationError(
                f"output_size must be an even integer >= 128, got {self.output_size}"
            )
        max_allowed = self.output_size // 8
        if self.min_radius < 2:
            raise ValidationError(f"min_radius must be >= 2, got {self.min_radius}")
        if self.max_radius < self.min_radius:
            raise ValidationError(
                f"max_radius ({self.max_radius}) must be >= min_radius ({self.min_radius})"
            )
        if self.max_radius > max_allowed:
            raise ValidationError(
                f"max_radius ({self.max_radius}) cannot exceed output_size // 8 ({max_allowed})"
            )
        if not 0.1 <= self.density <= 1.0:
            raise ValidationError(f"density must be within [0.1, 1.0], got {self.density}")
        if not 0 <= self.threshold <= 255:
            raise ValidationError(f"threshold must be within [0, 255], got {self.threshold}")
        if not 0.0 <= self.jitter_strength <= 1.0:
            raise ValidationError(
                f"jitter_strength must be within [0.0, 1.0], got {self.jitter_strength}"
            )


@dataclass(frozen=True)
class ExportConfig:
    """Validated specification for exporting a trimmed Ishihara video."""

    input_path: Path
    output_path: Path
    output_format: OutputFormat
    start_time: float
    end_time: float
    keep_audio: bool
    render: RenderConfig
    showcase_mode: bool = False
    workers: int = 0
    showcase_display_mode: VisionSimulationMode | None = None
    showcase_pip_mode: VisionSimulationMode | None = None

    def __post_init__(self) -> None:
        if self.start_time < 0.0:
            raise ValidationError(f"start_time must be >= 0.0, got {self.start_time}")
        if self.end_time <= self.start_time:
            raise ValidationError(
                f"end_time ({self.end_time}) must be > start_time ({self.start_time})"
            )
        if self.workers < 0:
            raise ValidationError(f"workers must be >= 0 (0 = auto), got {self.workers}")
        if self.showcase_mode and self.showcase_pip_mode is not None:
            effective_display = (
                self.showcase_display_mode
                if self.showcase_display_mode is not None
                else (
                    deficiency_to_sim_mode(self.render.deficiency)
                    if self.render.inverse_mode
                    else VisionSimulationMode.NORMAL
                )
            )
            if self.showcase_pip_mode == effective_display:
                raise ValidationError(
                    "showcase_pip_mode must differ from the active showcase display mode"
                )


@dataclass(frozen=True)
class CircleMesh:
    """Immutable circle packing geometry, jitter phases, dither grid, and palette indices."""

    centers_x: NDArray[np.int32]
    centers_y: NDArray[np.int32]
    radii: NDArray[np.int32]
    size: int
    plate_radius: float
    bg_palette_idx: NDArray[np.int32]
    fg_palette_idx: NDArray[np.int32]
    jitter_phase_x: NDArray[np.float32]
    jitter_phase_y: NDArray[np.float32]
    jitter_phase_r: NDArray[np.float32]
    dither_threshold: NDArray[np.float32]
    min_gap_px: float

    @property
    def dot_count(self) -> int:
        """Return total number of packed circles in the plate."""
        return int(self.radii.shape[0])


@dataclass(frozen=True)
class ExportProgress:
    """Progress snapshot emitted during video export."""

    current_frame: int
    total_frames: int
    stage: str
    elapsed_sec: float

    @property
    def fraction(self) -> float:
        """Return normalized progress in [0.0, 1.0]."""
        if self.total_frames <= 0:
            return 0.0
        return min(1.0, max(0.0, self.current_frame / float(self.total_frames)))


@dataclass(frozen=True)
class PresetPayload:
    """Serializable configuration bundle for saving and restoring user presets."""

    render: RenderConfig
    output_format: OutputFormat = OutputFormat.MP4
    keep_audio: bool = True
    showcase_mode: bool = False
    showcase_pip_mode: VisionSimulationMode | None = None

"""
Module: config
Description: Environment-driven application configuration with strict validation.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Default locale updated to en.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from ishihara_converter.models import ValidationError

_VALID_LOCALES = frozenset({"es", "en"})
_VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_MIN_OUTPUT_SIZE = 240
_MAX_OUTPUT_SIZE = 1920


def _load_dotenv_file(env_path: Path) -> dict[str, str]:
    """Read key=value pairs from a local .env file without external dependencies."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def _resolve_ffmpeg_binary(raw_value: str) -> str:
    """Resolve ffmpeg executable via PATH when an explicit file path is not given."""
    cleaned = raw_value.strip()
    if not cleaned:
        raise ValidationError("ISHIHARA_FFMPEG_PATH cannot be empty")
    candidate = Path(cleaned)
    if candidate.is_file():
        return str(candidate.resolve())
    resolved = shutil.which(cleaned)
    return resolved if resolved is not None else cleaned


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime configuration loaded from environment variables."""

    locale: str = "en"
    log_level: str = "INFO"
    ffmpeg_path: str = "ffmpeg"
    default_output_size: int = 640

    def __post_init__(self) -> None:
        if self.locale not in _VALID_LOCALES:
            raise ValidationError(
                f"Invalid locale {self.locale!r}; expected one of {sorted(_VALID_LOCALES)}"
            )
        if self.log_level.upper() not in _VALID_LOG_LEVELS:
            raise ValidationError(
                f"Invalid log level {self.log_level!r}; expected one of {sorted(_VALID_LOG_LEVELS)}"
            )
        if not self.ffmpeg_path.strip():
            raise ValidationError("ffmpeg_path cannot be empty")
        if (
            self.default_output_size < _MIN_OUTPUT_SIZE
            or self.default_output_size > _MAX_OUTPUT_SIZE
            or self.default_output_size % 2 != 0
        ):
            raise ValidationError(
                "default_output_size must be an even integer between "
                f"{_MIN_OUTPUT_SIZE} and {_MAX_OUTPUT_SIZE}"
            )

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> AppConfig:
        """Build an AppConfig from process environment with optional .env fallback."""
        dotenv_values = _load_dotenv_file(
            env_file if env_file is not None else Path.cwd() / ".env"
        )

        def _get(name: str, default: str) -> str:
            return os.environ.get(name, dotenv_values.get(name, default))

        locale = _get("ISHIHARA_LOCALE", "en").strip().lower()
        log_level = _get("ISHIHARA_LOG_LEVEL", "INFO").strip().upper()
        raw_ffmpeg = _get("ISHIHARA_FFMPEG_PATH", "ffmpeg")
        ffmpeg_path = _resolve_ffmpeg_binary(raw_ffmpeg)

        raw_size = _get("ISHIHARA_DEFAULT_OUTPUT_SIZE", "640").strip()
        try:
            output_size = int(raw_size)
        except ValueError as exc:
            raise ValidationError(
                f"ISHIHARA_DEFAULT_OUTPUT_SIZE must be an integer, got {raw_size!r}"
            ) from exc

        return cls(
            locale=locale,
            log_level=log_level,
            ffmpeg_path=ffmpeg_path,
            default_output_size=output_size,
        )


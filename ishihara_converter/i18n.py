"""
Module: i18n
Description: Locale JSON loader, runtime language switching, and safe interpolation.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add dynamic runtime set_locale switching.
"""

from __future__ import annotations

import json
from pathlib import Path

_LOCALES_DIR = Path(__file__).resolve().parent / "locales"


class Translator:
    """Loads localized UI copy from JSON files and supports dynamic locale swaps."""

    def __init__(self, locale: str = "en", locales_dir: Path | None = None) -> None:
        self._locales_dir = locales_dir or _LOCALES_DIR
        self.locale = locale
        self._messages = self._load_locale(locale)

    def _load_locale(self, locale: str) -> dict[str, object]:
        path = self._locales_dir / f"{locale}.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"Locale file not found for {locale!r}: {path}"
            )
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"Locale file {path} must contain a JSON object")
        return data

    def set_locale(self, locale: str) -> None:
        """Hot-reload UI dictionary for the requested locale code."""
        normalized = locale.strip().lower()
        self._messages = self._load_locale(normalized)
        self.locale = normalized

    def translate(self, key: str, **kwargs: object) -> str:
        """Resolve a dotted translation key with optional format arguments."""
        current: object = self._messages
        for part in key.split("."):
            if not isinstance(current, dict) or part not in current:
                return key
            current = current[part]

        if not isinstance(current, str):
            return key
        if not kwargs:
            return current
        try:
            return current.format(**kwargs)
        except (KeyError, ValueError):
            return current

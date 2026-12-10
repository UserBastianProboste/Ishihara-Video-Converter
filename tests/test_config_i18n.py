"""
Module: test_config_i18n
Description: Unit tests for AppConfig, EN/ES locale parity, presets, and discovery.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add set_locale, EN default check, and preset round-trip tests.
- 2026-12-10 [v2.1.0]: Verify showcase_pip_mode persistence in presets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from ishihara_converter.config import AppConfig
from ishihara_converter.i18n import Translator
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
from ishihara_converter.presets import load_preset, save_preset


def _collect_keys(node: dict[str, object], prefix: str = "") -> set[str]:
    keys: set[str] = set()
    for key, value in node.items():
        full = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            keys |= _collect_keys(value, full)
        else:
            keys.add(full)
    return keys


def test_locale_files_have_identical_keys_and_hot_swap() -> None:
    """Ensure EN and ES locale files share identical key trees and hot-swap cleanly."""
    locales_dir = Path(__file__).resolve().parent.parent / "ishihara_converter" / "locales"
    es_data = json.loads((locales_dir / "es.json").read_text(encoding="utf-8"))
    en_data = json.loads((locales_dir / "en.json").read_text(encoding="utf-8"))
    assert _collect_keys(es_data) == _collect_keys(en_data)

    translator = Translator("en", locales_dir=locales_dir)
    assert translator.locale == "en"
    assert translator.translate("tabs.encoder") == "Ishihara Video Encoder"

    translator.set_locale("es")
    assert translator.locale == "es"
    assert translator.translate("tabs.simulator") == "Simulador de Daltonismo"


def test_app_config_from_env_and_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Validate default EN locale, environment overrides, and fail-fast checks."""
    monkeypatch.delenv("ISHIHARA_LOCALE", raising=False)
    monkeypatch.delenv("ISHIHARA_LOG_LEVEL", raising=False)
    monkeypatch.delenv("ISHIHARA_DEFAULT_OUTPUT_SIZE", raising=False)

    default_cfg = AppConfig.from_env(env_file=tmp_path / "missing.env")
    assert default_cfg.locale == "en"

    env_file = tmp_path / ".env"
    env_file.write_text(
        "ISHIHARA_LOCALE=es\nISHIHARA_LOG_LEVEL=DEBUG\nISHIHARA_DEFAULT_OUTPUT_SIZE=720\n",
        encoding="utf-8",
    )
    cfg = AppConfig.from_env(env_file=env_file)
    assert cfg.locale == "es"
    assert cfg.log_level == "DEBUG"
    assert cfg.default_output_size == 720

    with pytest.raises(ValidationError):
        AppConfig(locale="fr")
    with pytest.raises(ValidationError):
        AppConfig(default_output_size=641)


def test_preset_save_and_load_round_trip(tmp_path: Path) -> None:
    """Verify JSON preset serialization round-trip and invalid payload rejection."""
    payload = PresetPayload(
        render=RenderConfig(
            deficiency=VisionDeficiency.BLUE_CONE_MONOCHROMACY,
            min_radius=4,
            max_radius=12,
            density=0.75,
            background=BackgroundMode.WHITE,
            output_size=720,
            threshold=140,
            invert_mask=True,
            seed=314,
            palette_preset=PalettePreset.CYBERPUNK,
            inverse_mode=True,
            jitter_strength=0.45,
            dithering=True,
        ),
        output_format=OutputFormat.WEBM,
        keep_audio=False,
        showcase_mode=True,
        showcase_pip_mode=VisionSimulationMode.NORMAL,
    )
    preset_path = save_preset(tmp_path / "custom.json", payload)
    loaded = load_preset(preset_path)
    assert loaded == payload

    bad_path = tmp_path / "bad.json"
    bad_path.write_text('{"render": {"deficiency": "unknown"}}', encoding="utf-8")
    with pytest.raises(ValidationError):
        load_preset(bad_path)


def test_root_launcher_discovers_ishihara_converter_when_present() -> None:
    """Confirm script.json conforms to the parent Script Varios launcher when present."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    if not (repo_root / "launcher" / "discovery.py").is_file():
        return
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from launcher.discovery import discover_scripts

    discovered = discover_scripts(repo_root)
    ids = {item.script_id for item in discovered}
    assert "ishihara_video_converter" in ids

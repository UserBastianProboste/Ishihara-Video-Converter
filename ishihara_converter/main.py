"""
Module: main
Description: Application bootstrapper wiring configuration, logging, i18n, and GUI.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add multiprocessing.freeze_support() for safe Windows process pooling.
"""

from __future__ import annotations

import multiprocessing
import sys

from ishihara_converter.config import AppConfig
from ishihara_converter.i18n import Translator
from ishihara_converter.logger import configure_logging
from ishihara_converter.ui.app import IshiharaApp


def main() -> int:
    """Initialize configuration, structured logging, i18n, and run the GUI loop."""
    multiprocessing.freeze_support()
    try:
        config = AppConfig.from_env()
        logger = configure_logging(config.log_level)
        translator = Translator(locale=config.locale)
        app = IshiharaApp(config=config, translator=translator, logger=logger)
        logger.info(
            "Launching IshiharaApp",
            extra={
                "context": {
                    "locale": config.locale,
                    "ffmpeg_path": config.ffmpeg_path,
                    "default_output_size": config.default_output_size,
                }
            },
        )
        app.mainloop()
        return 0
    except Exception as exc:
        fallback_logger = configure_logging("ERROR")
        fallback_logger.exception(
            "Fatal startup failure",
            extra={"context": {"error": str(exc)}},
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())

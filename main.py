"""
Module: main
Description: Standalone entrypoint for Ishihara Video Converter & Vision Simulator.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v2.0.0]: Initial standalone entrypoint.
"""

from __future__ import annotations

import multiprocessing
import sys

from ishihara_converter.main import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())


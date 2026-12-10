"""
Module: conftest
Description: Pytest configuration ensuring package import path resolution.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


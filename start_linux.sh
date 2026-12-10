#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 was not found in PATH. Please install Python 3.10+."
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "Creating local virtual environment in .venv ..."
    if ! python3 -m venv .venv; then
        echo "[ERROR] Failed to create virtual environment. Ensure python3-venv and python3-tk are installed."
        exit 1
    fi
fi

if ! .venv/bin/python -c "import numpy, cv2, PIL" >/dev/null 2>&1; then
    echo "Installing dependencies from requirements.txt ..."
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[WARNING] FFmpeg was not found in PATH. Video export requires FFmpeg."
    echo "You can still use the Image Simulator and static PNG/SVG export."
fi

echo "Launching Ishihara Video Converter ..."
exec .venv/bin/python main.py


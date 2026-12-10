# Ishihara Video Converter & Vision Simulator

A desktop Python application that transforms standard video clips into kinetic Ishihara color-vision plates and provides a real-time clinical color-deficiency image simulator.

## Visual Science & Engineering

- **Static Camouflage via CIE Confusion Lines:** Using IEC 61966-2-1 sRGB-to-LMS cone matrices and Vienot/Brettel D65 dichromacy projections, figure and background dot palettes are synthesized strictly along the missing/shifted cone confusion axis (`L`, `M`, `S`, or rod luminance). Randomized brightness across all dots removes monochromatic luminance cues so stationary frames remain camouflaged for the target profile.
- **Kinetic Reveal via Motion Coherence:** Dot geometry stays fixed on a deterministic spatial-hash circle mesh (with optional bounded harmonic micro-jitter). As the underlying video silhouette moves across frames, boundary-crossing dots swap metameric states without flickering in stationary regions, enabling temporal motion detection.
- **Inverse Mode (Trichromat Camouflage):** Injects high-variance confusion-axis chromatic noise while encoding figure/background contrast along an orthogonal axis visible to the target deficiency.

## Clinical Profiles (8 Modes + Normal)

- **Anomalous Trichromacy:** Red-Weak / Protanomaly, Green-Weak / Deuteranomaly, Blue-Weak / Tritanomaly
- **Dichromatic View:** Red-Blind / Protanopia, Green-Blind / Deuteranopia, Blue-Blind / Tritanopia
- **Monochromatic View:** Monochromacy / Achromatopsia, Blue Cone Monochromacy

## Key Features

- **Ishihara Video Encoder:** Center 1:1 crop & circular mask, 4 calibrated palette presets (*Classic Medical*, *High-Contrast*, *Pastel*, *Cyberpunk*), Bayer ordered dithering, harmonic jitter, live `"Simulate Selected Vision"` toggle, JSON presets, and PNG/SVG static plate export.
- **Parallel Rendering & Export:** Multi-core frame rendering via `ProcessPoolExecutor` piped directly to FFmpeg (`.mp4` H.264, `.webm` VP9 with optional `yuva420p` alpha, `.gif` palettegen/paletteuse) with time trimming and audio preservation.
- **Technical Showcase Mode:** Exports a `1280x720` diagnostic layout featuring synchronized Original & Simulated PiP feeds, a telemetry HUD, and a live CIE 1931 `(x, y)` chromaticity scatter plot.
- **Colorblindness Image Simulator:** Sub-50ms LUT-accelerated hot-swap viewer for `.png`, `.jpg`, `.jpeg`, and `.webp` images with Side-by-Side and draggable Split View comparisons.
- **Bilingual UI:** Live `EN | ES` toggle in the top header (English default).

## Requirements

- Python 3.10+ (with `tkinter`)
- `FFmpeg` available in `PATH` (or configured via `ISHIHARA_FFMPEG_PATH`)

## Quick Start

- **Windows:** Double-click `start_windows.bat` (creates `.venv`, installs dependencies, and launches the GUI).
- **Linux / macOS:** Run `chmod +x start_linux.sh && ./start_linux.sh`.

## Manual Installation & Usage

```bash
pip install -r requirements.txt
python main.py
```

Run the offline unit test suite:

```bash
pytest tests -v
```


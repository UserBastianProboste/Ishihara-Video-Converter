"""
Module: preview_panel
Description: Live Ishihara preview canvas, scrubber, simulation toggle, static export.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add Export Static Plate button and live refresh_translations support.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageTk

from ishihara_converter.i18n import Translator
from ishihara_converter.models import VideoMetadata
from ishihara_converter.ui.theme import (
    BG_ROOT,
    BORDER_SUBTLE,
    FONT_MONO,
    FONT_UI,
    FONT_UI_BOLD,
    TEXT_MUTED,
    TEXT_PRIMARY,
)


def _format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.d monospace timestamp."""
    clamped = max(0.0, seconds)
    mins = int(clamped // 60)
    rem = clamped - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def _build_checkerboard(width: int, height: int, tile: int = 16) -> Image.Image:
    """Create a dark Zinc checkerboard image to visualize transparent alpha output."""
    yy, xx = np.indices((height, width))
    pattern = ((xx // tile) + (yy // tile)) % 2
    rgb = np.where(pattern[..., None] == 0, 39, 58).astype(np.uint8)
    rgb_full = np.repeat(rgb, 3, axis=2)
    return Image.fromarray(rgb_full, mode="RGB")


class PreviewPanel(ttk.Frame):
    """Displays live Ishihara plate preview with scrubber, simulation, and export."""

    def __init__(
        self,
        parent: tk.Misc,
        translator: Translator,
        on_scrub: Callable[[float], None],
        on_toggle_simulation: Callable[[bool], None],
        on_export_static: Callable[[], None],
    ) -> None:
        super().__init__(parent, style="Surface.TFrame", padding=12)
        self._translator = translator
        self._on_scrub = on_scrub
        self._on_toggle_simulation = on_toggle_simulation
        self._on_export_static = on_export_static
        self._suppress_scrub_event = False

        self._last_frame: NDArray[np.uint8] | None = None
        self._photo_image: ImageTk.PhotoImage | None = None
        self._checker_cache: tuple[int, int, Image.Image] | None = None
        self._duration = 0.0
        self._last_meta: VideoMetadata | None = None
        self._last_stats: tuple[int, int] | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        header = ttk.Frame(self, style="Surface.TFrame")
        header.pack(fill="x", pady=(0, 8))

        self._title_lbl = ttk.Label(
            header,
            text=self._translator.translate("preview.title"),
            style="Surface.TLabel",
            font=FONT_UI_BOLD,
        )
        self._title_lbl.pack(side="left")

        badges = ttk.Frame(header, style="Surface.TFrame")
        badges.pack(side="right")

        self._dots_badge = ttk.Label(badges, text="--", style="Badge.TLabel")
        self._dots_badge.pack(side="left", padx=(0, 6))

        self._size_badge = ttk.Label(badges, text="--", style="Badge.TLabel")
        self._size_badge.pack(side="left", padx=(0, 6))

        self._video_badge = ttk.Label(badges, text="--", style="Badge.TLabel")
        self._video_badge.pack(side="left")

        self._canvas = tk.Canvas(
            self,
            bg=BG_ROOT,
            highlightthickness=1,
            highlightbackground=BORDER_SUBTLE,
            width=480,
            height=480,
        )
        self._canvas.pack(fill="both", expand=True)
        self._canvas.bind("<Configure>", self._on_canvas_resize)

        controls_top = ttk.Frame(self, style="Surface.TFrame")
        controls_top.pack(fill="x", pady=(10, 0))

        self._scrubber_lbl = ttk.Label(
            controls_top,
            text=self._translator.translate("preview.scrubber"),
            style="Surface.TLabel",
        )
        self._scrubber_lbl.pack(side="left", padx=(0, 8))

        self._time_var = tk.DoubleVar(value=0.0)
        self._scrubber = ttk.Scale(
            controls_top,
            from_=0.0,
            to=1.0,
            variable=self._time_var,
            style="Surface.Horizontal.TScale",
            command=self._handle_scrub,
        )
        self._scrubber.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._scrubber.state(["disabled"])

        self._time_label = ttk.Label(
            controls_top,
            text="00:00.0 / 00:00.0",
            style="Surface.TLabel",
            font=FONT_MONO,
        )
        self._time_label.pack(side="right")

        controls_bottom = ttk.Frame(self, style="Surface.TFrame")
        controls_bottom.pack(fill="x", pady=(8, 0))

        self._simulate_var = tk.BooleanVar(value=False)
        self._sim_checkbox = ttk.Checkbutton(
            controls_bottom,
            text=self._translator.translate("preview.simulate_toggle"),
            variable=self._simulate_var,
            style="Surface.TCheckbutton",
            command=self._handle_sim_toggle,
        )
        self._sim_checkbox.pack(side="left")

        self._export_static_btn = ttk.Button(
            controls_bottom,
            text=self._translator.translate("preview.export_static"),
            command=self._on_export_static,
        )
        self._export_static_btn.pack(side="right")
        self._export_static_btn.state(["disabled"])

        self._draw_empty_state()

    @property
    def simulate_deficiency(self) -> bool:
        """Return whether vision simulation preview is currently enabled."""
        return bool(self._simulate_var.get())

    @property
    def current_time(self) -> float:
        """Return currently selected preview timestamp in seconds."""
        return float(self._time_var.get())

    def refresh_translations(self) -> None:
        """Refresh all UI copy after a dynamic locale swap."""
        self._title_lbl.configure(text=self._translator.translate("preview.title"))
        self._scrubber_lbl.configure(text=self._translator.translate("preview.scrubber"))
        self._sim_checkbox.configure(
            text=self._translator.translate("preview.simulate_toggle")
        )
        self._export_static_btn.configure(
            text=self._translator.translate("preview.export_static")
        )
        if self._last_meta is not None:
            self._video_badge.configure(
                text=self._translator.translate(
                    "preview.meta_video",
                    fps=self._last_meta.fps,
                    duration=self._last_meta.duration_sec,
                )
            )
        if self._last_stats is not None:
            dot_count, output_size = self._last_stats
            self.set_plate_stats(dot_count, output_size)
        if self._last_frame is None:
            self._draw_empty_state()

    def set_video_metadata(self, metadata: VideoMetadata) -> None:
        """Update scrubber range and video metadata badge."""
        self._last_meta = metadata
        self._suppress_scrub_event = True
        try:
            self._scrubber.configure(from_=0.0, to=max(0.1, metadata.duration_sec))
            self._scrubber.state(["!disabled"])
            self._time_var.set(0.0)
        finally:
            self._suppress_scrub_event = False
        self._duration = metadata.duration_sec
        self._time_label.configure(
            text=f"00:00.0 / {_format_timestamp(metadata.duration_sec)}"
        )
        self._video_badge.configure(
            text=self._translator.translate(
                "preview.meta_video",
                fps=metadata.fps,
                duration=metadata.duration_sec,
            )
        )
        self._export_static_btn.state(["!disabled"])

    def set_plate_stats(self, dot_count: int, output_size: int) -> None:
        """Update packed dot count and square resolution badges."""
        self._last_stats = (dot_count, output_size)
        self._dots_badge.configure(
            text=self._translator.translate("preview.meta_dots", count=dot_count)
        )
        self._size_badge.configure(
            text=self._translator.translate("preview.meta_size", size=output_size)
        )

    def update_frame(self, frame_bgr_or_bgra: NDArray[np.uint8]) -> None:
        """Render a BGR or BGRA numpy frame into the centered square canvas."""
        self._last_frame = frame_bgr_or_bgra
        self._redraw_canvas()

    def _handle_scrub(self, _value: str) -> None:
        val = float(self._time_var.get())
        self._time_label.configure(
            text=f"{_format_timestamp(val)} / {_format_timestamp(self._duration)}"
        )
        if not self._suppress_scrub_event:
            self._on_scrub(val)

    def _handle_sim_toggle(self) -> None:
        self._on_toggle_simulation(bool(self._simulate_var.get()))

    def _on_canvas_resize(self, _event: tk.Event[tk.Canvas]) -> None:
        self._redraw_canvas()

    def _draw_empty_state(self) -> None:
        self._canvas.delete("all")
        cw = max(200, self._canvas.winfo_width())
        ch = max(200, self._canvas.winfo_height())
        self._canvas.create_text(
            cw // 2,
            ch // 2 - 14,
            text=self._translator.translate("preview.empty_title"),
            fill=TEXT_PRIMARY,
            font=FONT_UI_BOLD,
        )
        self._canvas.create_text(
            cw // 2,
            ch // 2 + 14,
            text=self._translator.translate("preview.empty_hint"),
            fill=TEXT_MUTED,
            font=FONT_UI,
            width=max(160, cw - 48),
            justify="center",
        )

    def _redraw_canvas(self) -> None:
        if self._last_frame is None:
            self._draw_empty_state()
            return

        cw = self._canvas.winfo_width()
        ch = self._canvas.winfo_height()
        if cw < 32 or ch < 32:
            cw, ch = 480, 480

        side = max(64, min(cw, ch) - 16)
        frame = self._last_frame
        if frame.shape[2] == 4:
            rgba = frame[:, :, [2, 1, 0, 3]]
            fg_img = Image.fromarray(rgba, mode="RGBA").resize(
                (side, side), Image.Resampling.BILINEAR
            )
            if self._checker_cache is None or self._checker_cache[:2] != (side, side):
                self._checker_cache = (side, side, _build_checkerboard(side, side))
            composite = self._checker_cache[2].copy()
            composite.paste(fg_img, (0, 0), fg_img)
            display_img = composite
        else:
            rgb = frame[:, :, ::-1]
            display_img = Image.fromarray(rgb, mode="RGB").resize(
                (side, side), Image.Resampling.BILINEAR
            )

        self._photo_image = ImageTk.PhotoImage(display_img)
        self._canvas.delete("all")
        self._canvas.create_image(
            cw // 2,
            ch // 2,
            image=self._photo_image,
            anchor="center",
        )

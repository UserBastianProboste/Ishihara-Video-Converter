"""
Module: simulator_panel
Description: Real-time hot-swap color vision image simulator tab with Side-by-Side and Split View.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v2.0.0]: Initial implementation.
"""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageTk

from ishihara_converter.colorimetry import FastImageSimulator
from ishihara_converter.i18n import Translator
from ishihara_converter.models import (
    VISION_CATEGORIES_MAP,
    VisionCategory,
    VisionSimulationMode,
)
from ishihara_converter.ui.theme import (
    ACCENT_PRIMARY,
    BG_CARD,
    BG_ROOT,
    BG_SURFACE,
    BORDER_SUBTLE,
    FONT_MONO,
    FONT_UI,
    FONT_UI_BOLD,
    TEXT_MUTED,
    TEXT_PRIMARY,
    bind_native_scroll,
)

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp"}
)


class SimulatorPanel(ttk.Frame):
    """Interactive hot-swap image simulator supporting all 8 deficiencies + Normal Vision."""

    def __init__(self, parent: tk.Misc, translator: Translator) -> None:
        super().__init__(parent, style="TFrame")
        self._translator = translator
        self._simulator = FastImageSimulator()

        self._orig_rgb: NDArray[np.uint8] | None = None
        self._sim_rgb: NDArray[np.uint8] | None = None
        self._photo_image: ImageTk.PhotoImage | None = None
        self._image_path: Path | None = None
        self._split_ratio = 0.50
        self._last_latency_ms = 0.0

        self._mode_var = tk.StringVar(value=VisionSimulationMode.NORMAL.value)
        self._view_mode_var = tk.StringVar(value="side_by_side")

        self._category_labels: list[tuple[ttk.Label, str]] = []
        self._profile_radios: list[tuple[ttk.Radiobutton, VisionSimulationMode]] = []

        self._build_layout()
        self.refresh_translations()

    def _build_layout(self) -> None:
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self, style="Surface.TFrame", padding=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        toolbar = ttk.Frame(left, style="Surface.TFrame")
        toolbar.pack(fill="x", pady=(0, 8))

        self._load_btn = ttk.Button(
            toolbar,
            text="",
            style="Primary.TButton",
            command=self._on_browse_image,
        )
        self._load_btn.pack(side="left", padx=(0, 8))

        self._save_btn = ttk.Button(
            toolbar,
            text="",
            command=self._on_save_image,
        )
        self._save_btn.pack(side="left", padx=(0, 12))
        self._save_btn.state(["disabled"])

        self._side_radio = ttk.Radiobutton(
            toolbar,
            text="",
            variable=self._view_mode_var,
            value="side_by_side",
            style="Surface.TRadiobutton",
            command=self._redraw_canvas,
        )
        self._side_radio.pack(side="left", padx=(0, 8))

        self._split_radio = ttk.Radiobutton(
            toolbar,
            text="",
            variable=self._view_mode_var,
            value="split",
            style="Surface.TRadiobutton",
            command=self._redraw_canvas,
        )
        self._split_radio.pack(side="left")

        self._latency_badge = ttk.Label(
            toolbar,
            text="0.0 ms",
            style="Badge.TLabel",
        )
        self._latency_badge.pack(side="right")

        self._canvas = tk.Canvas(
            left,
            bg=BG_ROOT,
            highlightthickness=1,
            highlightbackground=BORDER_SUBTLE,
            width=560,
            height=480,
        )
        self._canvas.pack(fill="both", expand=True)
        self._canvas.bind("<Configure>", lambda _e: self._redraw_canvas())
        self._canvas.bind("<Button-1>", self._on_canvas_drag)
        self._canvas.bind("<B1-Motion>", self._on_canvas_drag)

        self._hint_lbl = ttk.Label(
            left,
            text="",
            style="Status.TLabel",
            font=FONT_MONO,
        )
        self._hint_lbl.pack(anchor="w", pady=(6, 0))

        right = ttk.Frame(self, style="Surface.TFrame")
        right.grid(row=0, column=1, sticky="nsew")

        self._scroll_canvas = tk.Canvas(
            right,
            bg=BG_SURFACE,
            highlightthickness=0,
            width=360,
        )
        scrollbar = ttk.Scrollbar(
            right,
            orient="vertical",
            command=self._scroll_canvas.yview,
            style="Vertical.TScrollbar",
        )
        self._sidebar_inner = ttk.Frame(
            self._scroll_canvas, style="Surface.TFrame", padding=10
        )
        win_id = self._scroll_canvas.create_window(
            (0, 0), window=self._sidebar_inner, anchor="nw"
        )
        self._scroll_canvas.configure(yscrollcommand=scrollbar.set)
        self._scroll_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self._sidebar_inner.bind(
            "<Configure>",
            lambda _e: self._scroll_canvas.configure(
                scrollregion=self._scroll_canvas.bbox("all")
            ),
        )
        self._scroll_canvas.bind(
            "<Configure>",
            lambda e: self._scroll_canvas.itemconfigure(win_id, width=e.width),
        )
        bind_native_scroll(self._scroll_canvas, right)

        self._sidebar_title = ttk.Label(
            self._sidebar_inner,
            text="",
            style="Surface.TLabel",
            font=FONT_UI_BOLD,
        )
        self._sidebar_title.pack(anchor="w", pady=(0, 8))

        normal_card = ttk.Frame(self._sidebar_inner, style="Card.TFrame", padding=10)
        normal_card.pack(fill="x", pady=(0, 8))
        normal_rb = ttk.Radiobutton(
            normal_card,
            text="",
            variable=self._mode_var,
            value=VisionSimulationMode.NORMAL.value,
            style="Card.TRadiobutton",
            command=self._on_mode_selected,
        )
        normal_rb.pack(anchor="w")
        self._profile_radios.append((normal_rb, VisionSimulationMode.NORMAL))

        for cat in VisionCategory:
            card = ttk.Frame(self._sidebar_inner, style="Card.TFrame", padding=10)
            card.pack(fill="x", pady=(0, 8))
            cat_lbl = ttk.Label(card, text="", style="SectionTitle.TLabel")
            cat_lbl.pack(anchor="w", pady=(0, 6))
            self._category_labels.append((cat_lbl, f"categories.{cat.value}"))

            for deficiency in VISION_CATEGORIES_MAP[cat]:
                mode = VisionSimulationMode(deficiency.value)
                rb = ttk.Radiobutton(
                    card,
                    text="",
                    variable=self._mode_var,
                    value=mode.value,
                    style="Card.TRadiobutton",
                    command=self._on_mode_selected,
                )
                rb.pack(anchor="w", pady=2)
                self._profile_radios.append((rb, mode))

    def refresh_translations(self) -> None:
        """Refresh all simulator UI copy dynamically on locale switch."""
        self._load_btn.configure(text=self._translator.translate("simulator.load_image"))
        self._save_btn.configure(text=self._translator.translate("simulator.save_image"))
        self._side_radio.configure(
            text=self._translator.translate("simulator.view_side_by_side")
        )
        self._split_radio.configure(
            text=self._translator.translate("simulator.view_split")
        )
        self._sidebar_title.configure(
            text=self._translator.translate("simulator.sidebar_title")
        )
        self._latency_badge.configure(
            text=self._translator.translate(
                "simulator.latency_badge", ms=self._last_latency_ms
            )
        )
        for lbl, key in self._category_labels:
            lbl.configure(text=self._translator.translate(key))
        for rb, mode in self._profile_radios:
            rb.configure(
                text=self._translator.translate(f"deficiencies.{mode.value}")
            )
        self._redraw_canvas()

    def load_image(self, path: Path) -> None:
        """Load an image file, downscale if oversized for instant preview, and simulate."""
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise ValueError(f"Image file not found: {resolved}")
        if resolved.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {resolved.suffix}")

        with Image.open(resolved) as pil_img:
            rgb_img = pil_img.convert("RGB")
            max_dim = 1280
            if max(rgb_img.size) > max_dim:
                rgb_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            arr = np.asarray(rgb_img, dtype=np.uint8)

        self.set_image_array(arr, source_path=resolved)

    def set_image_array(
        self,
        rgb_u8: NDArray[np.uint8],
        source_path: Path | None = None,
    ) -> None:
        """Load an RGB uint8 image directly into the fast LUT simulator."""
        self._image_path = source_path
        self._orig_rgb = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
        self._simulator.set_image(self._orig_rgb)
        self._save_btn.state(["!disabled"])
        self._apply_current_mode()

    def select_mode(self, mode: VisionSimulationMode) -> float:
        """Hot-swap active simulation mode and return render latency in milliseconds."""
        self._mode_var.set(mode.value)
        return self._apply_current_mode()

    def _on_mode_selected(self) -> None:
        self._apply_current_mode()

    def _apply_current_mode(self) -> float:
        if self._orig_rgb is None:
            return 0.0
        mode = VisionSimulationMode(self._mode_var.get())
        t0 = time.perf_counter()
        self._sim_rgb = self._simulator.simulate(mode)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._last_latency_ms = elapsed_ms
        self._latency_badge.configure(
            text=self._translator.translate("simulator.latency_badge", ms=elapsed_ms)
        )
        self._redraw_canvas()
        return elapsed_ms

    def _on_browse_image(self) -> None:
        selected = filedialog.askopenfilename(
            title=self._translator.translate("dialogs.select_image_title"),
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.webp"),
                ("All files", "*.*"),
            ],
        )
        if not selected:
            return
        try:
            self.load_image(Path(selected))
        except Exception as exc:
            messagebox.showerror(
                self._translator.translate("dialogs.validation_title"),
                str(exc),
            )

    def _on_save_image(self) -> None:
        if self._sim_rgb is None:
            return
        mode_name = self._mode_var.get()
        default_name = (
            f"{self._image_path.stem}_{mode_name}.png"
            if self._image_path is not None
            else f"simulated_{mode_name}.png"
        )
        save_path = filedialog.asksaveasfilename(
            title=self._translator.translate("dialogs.save_image_title"),
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("WebP", "*.webp")],
        )
        if not save_path:
            return
        Image.fromarray(self._sim_rgb, mode="RGB").save(save_path)
        self._hint_lbl.configure(
            text=self._translator.translate(
                "status.image_saved", name=Path(save_path).name
            )
        )

    def _on_canvas_drag(self, event: tk.Event[tk.Canvas]) -> None:
        if self._view_mode_var.get() != "split" or self._orig_rgb is None:
            return
        bounds = getattr(self, "_split_bounds", None)
        if bounds is None:
            return
        x0, x1 = bounds
        if x1 <= x0:
            return
        self._split_ratio = float(np.clip((event.x - x0) / float(x1 - x0), 0.05, 0.95))
        self._redraw_canvas()

    def _redraw_canvas(self) -> None:
        self._canvas.delete("all")
        cw = max(240, self._canvas.winfo_width())
        ch = max(240, self._canvas.winfo_height())

        if self._orig_rgb is None or self._sim_rgb is None:
            self._split_bounds = None
            self._hint_lbl.configure(text="")
            self._canvas.create_text(
                cw // 2,
                ch // 2 - 14,
                text=self._translator.translate("simulator.empty_title"),
                fill=TEXT_PRIMARY,
                font=FONT_UI_BOLD,
            )
            self._canvas.create_text(
                cw // 2,
                ch // 2 + 16,
                text=self._translator.translate("simulator.empty_hint"),
                fill=TEXT_MUTED,
                font=FONT_UI,
                width=max(180, cw - 48),
                justify="center",
            )
            return

        orig_h, orig_w = self._orig_rgb.shape[:2]
        orig_lbl = self._translator.translate("simulator.original_label")
        mode_lbl = self._translator.translate(
            f"deficiencies.{self._mode_var.get()}"
        )

        if self._view_mode_var.get() == "split":
            self._hint_lbl.configure(
                text=self._translator.translate("simulator.split_hint")
            )
            avail_w = max(80, cw - 24)
            avail_h = max(80, ch - 42)
            scale = min(avail_w / float(orig_w), avail_h / float(orig_h))
            disp_w = max(20, int(round(orig_w * scale)))
            disp_h = max(20, int(round(orig_h * scale)))

            left_pil = Image.fromarray(self._orig_rgb, mode="RGB").resize(
                (disp_w, disp_h), Image.Resampling.BILINEAR
            )
            right_pil = Image.fromarray(self._sim_rgb, mode="RGB").resize(
                (disp_w, disp_h), Image.Resampling.BILINEAR
            )
            left_arr = np.asarray(left_pil, dtype=np.uint8)
            right_arr = np.asarray(right_pil, dtype=np.uint8)
            split_px = max(1, min(disp_w - 1, int(round(disp_w * self._split_ratio))))

            combined = np.empty_like(left_arr)
            combined[:, :split_px] = left_arr[:, :split_px]
            combined[:, split_px:] = right_arr[:, split_px:]

            self._photo_image = ImageTk.PhotoImage(Image.fromarray(combined, mode="RGB"))
            x0 = (cw - disp_w) // 2
            y0 = (ch - disp_h) // 2 + 8
            self._split_bounds = (x0, x0 + disp_w)

            self._canvas.create_image(x0, y0, image=self._photo_image, anchor="nw")
            div_x = x0 + split_px
            self._canvas.create_line(
                div_x, y0, div_x, y0 + disp_h, fill=ACCENT_PRIMARY, width=2
            )
            self._canvas.create_oval(
                div_x - 6,
                y0 + disp_h // 2 - 6,
                div_x + 6,
                y0 + disp_h // 2 + 6,
                fill=ACCENT_PRIMARY,
                outline=TEXT_PRIMARY,
                width=1,
            )
            self._canvas.create_text(
                x0 + 6,
                y0 - 12,
                text=orig_lbl,
                fill=TEXT_MUTED,
                font=FONT_UI_BOLD,
                anchor="w",
            )
            self._canvas.create_text(
                x0 + disp_w - 6,
                y0 - 12,
                text=mode_lbl,
                fill=TEXT_PRIMARY,
                font=FONT_UI_BOLD,
                anchor="e",
            )
            return

        self._split_bounds = None
        self._hint_lbl.configure(text="")
        gap = 12
        pane_w = max(60, (cw - 36 - gap) // 2)
        pane_h = max(60, ch - 46)
        scale = min(pane_w / float(orig_w), pane_h / float(orig_h))
        disp_w = max(20, int(round(orig_w * scale)))
        disp_h = max(20, int(round(orig_h * scale)))

        left_pil = Image.fromarray(self._orig_rgb, mode="RGB").resize(
            (disp_w, disp_h), Image.Resampling.BILINEAR
        )
        right_pil = Image.fromarray(self._sim_rgb, mode="RGB").resize(
            (disp_w, disp_h), Image.Resampling.BILINEAR
        )
        spacer = np.full((disp_h, gap, 3), 9, dtype=np.uint8)
        canvas_arr = np.hstack(
            [
                np.asarray(left_pil, dtype=np.uint8),
                spacer,
                np.asarray(right_pil, dtype=np.uint8),
            ]
        )
        self._photo_image = ImageTk.PhotoImage(Image.fromarray(canvas_arr, mode="RGB"))
        total_w = disp_w * 2 + gap
        x0 = (cw - total_w) // 2
        y0 = (ch - disp_h) // 2 + 8

        self._canvas.create_image(x0, y0, image=self._photo_image, anchor="nw")
        self._canvas.create_text(
            x0 + disp_w // 2,
            y0 - 12,
            text=orig_lbl,
            fill=TEXT_MUTED,
            font=FONT_UI_BOLD,
        )
        self._canvas.create_text(
            x0 + disp_w + gap + disp_w // 2,
            y0 - 12,
            text=mode_lbl,
            fill=TEXT_PRIMARY,
            font=FONT_UI_BOLD,
        )
        _ = BG_CARD


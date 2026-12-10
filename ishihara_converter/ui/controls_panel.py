"""
Module: controls_panel
Description: Scrollable encoder sidebar for presets, 8-profile colorimetry, jitter, and export.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add 8 profiles, presets, jitter, dithering, showcase, and live i18n.
- 2026-12-10 [v2.1.0]: Add collapsible Showcase PiP selector excluding active display mode.
"""

from __future__ import annotations

import secrets
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import ttk

from ishihara_converter.i18n import Translator
from ishihara_converter.models import (
    BackgroundMode,
    ExportProgress,
    OutputFormat,
    PalettePreset,
    PresetPayload,
    RenderConfig,
    ValidationError,
    VideoMetadata,
    VisionCategory,
    VisionDeficiency,
    VisionSimulationMode,
    VISION_CATEGORIES_MAP,
    deficiency_to_sim_mode,
)
from ishihara_converter.ui.theme import BG_CARD, BG_SURFACE, bind_native_scroll

_RESOLUTION_CHOICES: tuple[int, ...] = (480, 640, 720, 1080)


class ControlsPanel(ttk.Frame):
    """Right-hand parameter sidebar hosting grouped configuration and export cards."""

    def __init__(
        self,
        parent: tk.Misc,
        translator: Translator,
        default_output_size: int,
        on_browse: Callable[[], None],
        on_params_changed: Callable[[], None],
        on_auto_threshold: Callable[[], None],
        on_save_preset: Callable[[], None],
        on_load_preset: Callable[[], None],
        on_export: Callable[[], None],
        on_cancel: Callable[[], None],
    ) -> None:
        super().__init__(parent, style="Surface.TFrame")
        self._translator = translator
        self._on_browse = on_browse
        self._on_params_changed = on_params_changed
        self._on_auto_threshold = on_auto_threshold
        self._on_save_preset = on_save_preset
        self._on_load_preset = on_load_preset
        self._on_export = on_export
        self._on_cancel = on_cancel
        self._suppress_events = False
        self._video_duration = 0.0
        self._has_video = False

        self._deficiency_order: list[VisionDeficiency] = [
            item
            for cat in VisionCategory
            for item in VISION_CATEGORIES_MAP[cat]
        ]
        self._deficiency_map: dict[str, VisionDeficiency] = {}
        self._palette_map: dict[str, PalettePreset] = {}
        self._background_map: dict[str, BackgroundMode] = {}
        self._format_map: dict[str, OutputFormat] = {}
        self._size_map: dict[str, int] = {
            f"{val}x{val}": val for val in _RESOLUTION_CHOICES
        }
        if default_output_size not in _RESOLUTION_CHOICES:
            self._size_map[f"{default_output_size}x{default_output_size}"] = (
                default_output_size
            )
        self._default_size_label = f"{default_output_size}x{default_output_size}"

        self._selected_deficiency = VisionDeficiency.DEUTERANOPIA
        self._selected_palette = PalettePreset.CLASSIC_MEDICAL
        self._selected_background = BackgroundMode.BLACK
        self._selected_format = OutputFormat.MP4
        self._showcase_display_mode = VisionSimulationMode.NORMAL
        self._selected_showcase_pip = VisionSimulationMode.DEUTERANOPIA
        self._showcase_pip_custom = False
        self._showcase_pip_map: dict[str, VisionSimulationMode] = {}

        self._section_labels: list[tuple[ttk.Label, str]] = []
        self._text_widgets: list[tuple[tk.Widget, str]] = []

        self._build_scrollable_container()
        self._build_cards()
        self.refresh_translations()

    def _build_scrollable_container(self) -> None:
        self._scroll_canvas = tk.Canvas(
            self,
            bg=BG_SURFACE,
            highlightthickness=0,
            width=390,
        )
        self._scrollbar = ttk.Scrollbar(
            self,
            orient="vertical",
            command=self._scroll_canvas.yview,
            style="Vertical.TScrollbar",
        )
        self._inner = ttk.Frame(self._scroll_canvas, style="Surface.TFrame", padding=10)
        self._inner_window = self._scroll_canvas.create_window(
            (0, 0), window=self._inner, anchor="nw"
        )

        self._scroll_canvas.configure(yscrollcommand=self._scrollbar.set)
        self._scroll_canvas.pack(side="left", fill="both", expand=True)
        self._scrollbar.pack(side="right", fill="y")

        self._inner.bind(
            "<Configure>",
            lambda _e: self._scroll_canvas.configure(
                scrollregion=self._scroll_canvas.bbox("all")
            ),
        )
        self._scroll_canvas.bind(
            "<Configure>",
            lambda e: self._scroll_canvas.itemconfigure(
                self._inner_window, width=e.width
            ),
        )
        bind_native_scroll(self._scroll_canvas, self)

    def _new_card(self, title_key: str) -> ttk.Frame:
        card = ttk.Frame(self._inner, style="Card.TFrame", padding=10)
        card.pack(fill="x", pady=(0, 8))
        lbl = ttk.Label(
            card,
            text=self._translator.translate(title_key),
            style="SectionTitle.TLabel",
        )
        lbl.pack(anchor="w", pady=(0, 6))
        self._section_labels.append((lbl, title_key))
        return card

    def _reg(self, widget: tk.Widget, key: str) -> tk.Widget:
        self._text_widgets.append((widget, key))
        return widget

    def _build_cards(self) -> None:
        self._build_presets_card()
        self._build_input_card()
        self._build_trim_card()
        self._build_deficiency_card()
        self._build_granularity_card()
        self._build_export_card()

    def _build_presets_card(self) -> None:
        card = self._new_card("sections.presets")
        row = tk.Frame(card, bg=BG_CARD, highlightthickness=0)
        row.pack(fill="x")
        row.columnconfigure(0, weight=1)
        row.columnconfigure(1, weight=1)

        self._save_preset_btn = ttk.Button(
            row,
            text="",
            command=self._on_save_preset,
        )
        self._save_preset_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self._reg(self._save_preset_btn, "controls.save_preset")

        self._load_preset_btn = ttk.Button(
            row,
            text="",
            command=self._on_load_preset,
        )
        self._load_preset_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self._reg(self._load_preset_btn, "controls.load_preset")

    def _build_input_card(self) -> None:
        card = self._new_card("sections.input")
        row = tk.Frame(card, bg=BG_CARD, highlightthickness=0)
        row.pack(fill="x")

        self._file_var = tk.StringVar(
            value=self._translator.translate("controls.no_file")
        )
        file_entry = ttk.Entry(row, textvariable=self._file_var, state="readonly")
        file_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self._browse_btn = ttk.Button(
            row,
            text="",
            command=self._on_browse,
        )
        self._browse_btn.pack(side="right")
        self._reg(self._browse_btn, "controls.browse")

    def _build_trim_card(self) -> None:
        card = self._new_card("sections.trim")

        self._start_var = tk.DoubleVar(value=0.0)
        self._end_var = tk.DoubleVar(value=1.0)
        self._start_text_var = tk.StringVar(value="0.00")
        self._end_text_var = tk.StringVar(value="1.00")

        self._start_scale, start_entry = self._add_trim_row(
            card,
            "controls.start_time",
            self._start_var,
            self._start_text_var,
            self._on_start_scale,
            self._on_start_entry,
        )
        self._end_scale, end_entry = self._add_trim_row(
            card,
            "controls.end_time",
            self._end_var,
            self._end_text_var,
            self._on_end_scale,
            self._on_end_entry,
        )
        self._trim_widgets: tuple[ttk.Scale, ttk.Entry, ttk.Scale, ttk.Entry] = (
            self._start_scale,
            start_entry,
            self._end_scale,
            end_entry,
        )
        self._set_trim_enabled(False)

    def _add_trim_row(
        self,
        parent: ttk.Frame,
        label_key: str,
        var: tk.DoubleVar,
        text_var: tk.StringVar,
        on_scale: Callable[[str], None],
        on_entry: Callable[[tk.Event[ttk.Entry]], None],
    ) -> tuple[ttk.Scale, ttk.Entry]:
        row = tk.Frame(parent, bg=BG_CARD, highlightthickness=0)
        row.pack(fill="x", pady=2)
        lbl = ttk.Label(row, text="", style="Card.TLabel", width=11)
        lbl.pack(side="left")
        self._reg(lbl, label_key)
        scale = ttk.Scale(row, from_=0.0, to=1.0, variable=var, command=on_scale)
        scale.pack(side="left", fill="x", expand=True, padx=6)
        entry = ttk.Entry(row, textvariable=text_var, width=7, justify="right")
        entry.pack(side="right")
        entry.bind("<Return>", on_entry)
        entry.bind("<FocusOut>", on_entry)
        return scale, entry

    def _build_deficiency_card(self) -> None:
        card = self._new_card("sections.deficiency")

        def_lbl = ttk.Label(card, text="", style="Card.TLabel")
        def_lbl.pack(anchor="w")
        self._reg(def_lbl, "controls.deficiency_label")

        self._deficiency_var = tk.StringVar()
        self._deficiency_combo = ttk.Combobox(
            card,
            textvariable=self._deficiency_var,
            state="readonly",
        )
        self._deficiency_combo.pack(fill="x", pady=(2, 8))
        self._deficiency_combo.bind("<<ComboboxSelected>>", self._on_deficiency_selected)

        pal_lbl = ttk.Label(card, text="", style="Card.TLabel")
        pal_lbl.pack(anchor="w")
        self._reg(pal_lbl, "controls.palette_preset_label")

        self._palette_var = tk.StringVar()
        self._palette_combo = ttk.Combobox(
            card,
            textvariable=self._palette_var,
            state="readonly",
        )
        self._palette_combo.pack(fill="x", pady=(2, 8))
        self._palette_combo.bind("<<ComboboxSelected>>", self._on_palette_selected)

        self._inverse_var = tk.BooleanVar(value=False)
        self._inverse_check = ttk.Checkbutton(
            card,
            text="",
            variable=self._inverse_var,
            style="Card.TCheckbutton",
            command=self._notify_params,
        )
        self._inverse_check.pack(anchor="w", pady=(0, 8))
        self._reg(self._inverse_check, "controls.inverse_mode")

        thresh_hdr = tk.Frame(card, bg=BG_CARD, highlightthickness=0)
        thresh_hdr.pack(fill="x")
        t_lbl = ttk.Label(thresh_hdr, text="", style="Card.TLabel")
        t_lbl.pack(side="left")
        self._reg(t_lbl, "controls.threshold_label")
        self._thresh_val_label = ttk.Label(
            thresh_hdr, text="128", style="CardValue.TLabel"
        )
        self._thresh_val_label.pack(side="right")

        thresh_row = tk.Frame(card, bg=BG_CARD, highlightthickness=0)
        thresh_row.pack(fill="x", pady=(2, 6))
        self._threshold_var = tk.IntVar(value=128)
        self._threshold_scale = ttk.Scale(
            thresh_row,
            from_=0,
            to=255,
            variable=self._threshold_var,
            command=self._on_threshold_changed,
        )
        self._threshold_scale.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._auto_thresh_btn = ttk.Button(
            thresh_row,
            text="",
            command=self._on_auto_threshold,
        )
        self._auto_thresh_btn.pack(side="right")
        self._reg(self._auto_thresh_btn, "controls.auto_threshold")

        self._dither_var = tk.BooleanVar(value=False)
        self._dither_check = ttk.Checkbutton(
            card,
            text="",
            variable=self._dither_var,
            style="Card.TCheckbutton",
            command=self._notify_params,
        )
        self._dither_check.pack(anchor="w", pady=(0, 4))
        self._reg(self._dither_check, "controls.dithering")

        self._invert_var = tk.BooleanVar(value=False)
        self._invert_check = ttk.Checkbutton(
            card,
            text="",
            variable=self._invert_var,
            style="Card.TCheckbutton",
            command=self._notify_params,
        )
        self._invert_check.pack(anchor="w")
        self._reg(self._invert_check, "controls.invert_mask")

    def _build_granularity_card(self) -> None:
        card = self._new_card("sections.granularity")

        self._min_r_var = tk.IntVar(value=5)
        self._min_r_lbl = self._add_slider_row(
            card,
            "controls.min_radius",
            self._min_r_var,
            3,
            14,
            self._on_min_radius_changed,
            "5",
        )

        self._max_r_var = tk.IntVar(value=14)
        self._max_r_lbl = self._add_slider_row(
            card,
            "controls.max_radius",
            self._max_r_var,
            6,
            28,
            self._on_max_radius_changed,
            "14",
        )

        self._density_var = tk.DoubleVar(value=0.80)
        self._density_lbl = self._add_slider_row(
            card,
            "controls.density",
            self._density_var,
            0.20,
            1.00,
            self._on_density_changed,
            "0.80",
        )

        self._jitter_var = tk.DoubleVar(value=0.00)
        self._jitter_lbl = self._add_slider_row(
            card,
            "controls.jitter",
            self._jitter_var,
            0.00,
            1.00,
            self._on_jitter_changed,
            "0.00",
        )

        seed_row = tk.Frame(card, bg=BG_CARD, highlightthickness=0)
        seed_row.pack(fill="x", pady=(4, 6))
        seed_lbl = ttk.Label(seed_row, text="", style="Card.TLabel")
        seed_lbl.pack(side="left")
        self._reg(seed_lbl, "controls.seed")

        self._seed_var = tk.IntVar(value=42)
        self._seed_spin = ttk.Spinbox(
            seed_row,
            from_=0,
            to=999999,
            textvariable=self._seed_var,
            width=9,
            command=self._notify_params,
        )
        self._seed_spin.pack(side="left", padx=8)
        self._seed_spin.bind("<Return>", self._notify_params)
        self._seed_spin.bind("<FocusOut>", self._notify_params)

        rand_btn = ttk.Button(
            seed_row,
            text="",
            command=self._randomize_seed,
        )
        rand_btn.pack(side="right")
        self._reg(rand_btn, "controls.randomize_seed")

        bg_lbl = ttk.Label(card, text="", style="Card.TLabel")
        bg_lbl.pack(anchor="w")
        self._reg(bg_lbl, "controls.background")

        self._bg_var = tk.StringVar()
        self._bg_combo = ttk.Combobox(
            card,
            textvariable=self._bg_var,
            state="readonly",
        )
        self._bg_combo.pack(fill="x", pady=(2, 0))
        self._bg_combo.bind("<<ComboboxSelected>>", self._on_bg_selected)

    def _add_slider_row(
        self,
        parent: ttk.Frame,
        label_key: str,
        var: tk.Variable,
        low: float,
        high: float,
        command: Callable[[str], None],
        initial_text: str,
    ) -> ttk.Label:
        hdr = tk.Frame(parent, bg=BG_CARD, highlightthickness=0)
        hdr.pack(fill="x", pady=(2, 0))
        lbl = ttk.Label(hdr, text="", style="Card.TLabel")
        lbl.pack(side="left")
        self._reg(lbl, label_key)
        val_lbl = ttk.Label(hdr, text=initial_text, style="CardValue.TLabel")
        val_lbl.pack(side="right")
        scale = ttk.Scale(parent, from_=low, to=high, variable=var, command=command)
        scale.pack(fill="x", pady=(1, 4))
        return val_lbl

    def _build_export_card(self) -> None:
        card = self._new_card("sections.export")

        grid = tk.Frame(card, bg=BG_CARD, highlightthickness=0)
        grid.pack(fill="x", pady=(0, 6))
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        fmt_lbl = ttk.Label(grid, text="", style="Card.TLabel")
        fmt_lbl.grid(row=0, column=0, sticky="w", padx=(0, 4))
        self._reg(fmt_lbl, "controls.output_format")

        size_lbl = ttk.Label(grid, text="", style="Card.TLabel")
        size_lbl.grid(row=0, column=1, sticky="w", padx=(4, 0))
        self._reg(size_lbl, "controls.output_size")

        self._format_var = tk.StringVar()
        self._format_combo = ttk.Combobox(
            grid,
            textvariable=self._format_var,
            state="readonly",
        )
        self._format_combo.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=(2, 0))
        self._format_combo.bind("<<ComboboxSelected>>", self._on_format_changed)

        size_labels = list(self._size_map.keys())
        self._size_var = tk.StringVar(value=self._default_size_label)
        self._size_combo = ttk.Combobox(
            grid,
            textvariable=self._size_var,
            values=size_labels,
            state="readonly",
        )
        self._size_combo.grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=(2, 0))
        self._size_combo.bind("<<ComboboxSelected>>", self._notify_params)

        self._keep_audio_var = tk.BooleanVar(value=True)
        self._audio_check = ttk.Checkbutton(
            card,
            text="",
            variable=self._keep_audio_var,
            style="Card.TCheckbutton",
        )
        self._audio_check.pack(anchor="w", pady=(6, 0))
        self._reg(self._audio_check, "controls.keep_audio")

        self._audio_note_lbl = ttk.Label(card, text="", style="CardHint.TLabel")
        self._audio_note_lbl.pack(anchor="w", pady=(1, 4))

        self._showcase_var = tk.BooleanVar(value=False)
        self._showcase_check = ttk.Checkbutton(
            card,
            text="",
            variable=self._showcase_var,
            style="Card.TCheckbutton",
            command=self._on_showcase_toggled,
        )
        self._showcase_check.pack(anchor="w", pady=(0, 6))
        self._reg(self._showcase_check, "controls.showcase_mode")

        self._showcase_pip_frame = tk.Frame(card, bg=BG_CARD, highlightthickness=0)
        pip_lbl = ttk.Label(self._showcase_pip_frame, text="", style="Card.TLabel")
        pip_lbl.pack(anchor="w")
        self._reg(pip_lbl, "controls.showcase_pip_label")

        self._showcase_pip_var = tk.StringVar()
        self._showcase_pip_combo = ttk.Combobox(
            self._showcase_pip_frame,
            textvariable=self._showcase_pip_var,
            state="readonly",
        )
        self._showcase_pip_combo.pack(fill="x", pady=(2, 6))
        self._showcase_pip_combo.bind(
            "<<ComboboxSelected>>", self._on_showcase_pip_selected
        )

        self._export_btn_row = tk.Frame(card, bg=BG_CARD, highlightthickness=0)
        self._export_btn_row.pack(fill="x", pady=(2, 8))
        btn_row = self._export_btn_row

        self._render_btn = ttk.Button(
            btn_row,
            text="",
            style="Primary.TButton",
            command=self._on_export,
        )
        self._render_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._render_btn.state(["disabled"])
        self._reg(self._render_btn, "controls.render_btn")

        self._cancel_btn = ttk.Button(
            btn_row,
            text="",
            style="Danger.TButton",
            command=self._on_cancel,
        )
        self._cancel_btn.pack(side="right")
        self._cancel_btn.state(["disabled"])
        self._reg(self._cancel_btn, "controls.cancel_btn")

        self._progress_var = tk.DoubleVar(value=0.0)
        self._progress = ttk.Progressbar(
            card,
            orient="horizontal",
            mode="determinate",
            maximum=100.0,
            variable=self._progress_var,
        )
        self._progress.pack(fill="x", pady=(0, 4))

        self._status_lbl = ttk.Label(
            card,
            text="",
            style="CardHint.TLabel",
            wraplength=340,
        )
        self._status_lbl.pack(anchor="w")

    def _rebuild_combobox_mappings(self) -> None:
        self._deficiency_map = {}
        def_values: list[str] = []
        selected_def_label = ""
        for cat in VisionCategory:
            cat_label = self._translator.translate(f"categories.{cat.value}")
            for item in VISION_CATEGORIES_MAP[cat]:
                item_label = self._translator.translate(f"deficiencies.{item.value}")
                display = f"[{cat_label}] {item_label}"
                self._deficiency_map[display] = item
                def_values.append(display)
                if item == self._selected_deficiency:
                    selected_def_label = display
        self._deficiency_combo.configure(values=def_values)
        self._deficiency_var.set(selected_def_label or def_values[0])

        self._palette_map = {
            self._translator.translate(f"palettes.{item.value}"): item
            for item in PalettePreset
        }
        pal_values = list(self._palette_map.keys())
        self._palette_combo.configure(values=pal_values)
        self._palette_var.set(
            next(
                (k for k, v in self._palette_map.items() if v == self._selected_palette),
                pal_values[0],
            )
        )

        self._background_map = {
            self._translator.translate(f"backgrounds.{item.value}"): item
            for item in BackgroundMode
        }
        bg_values = list(self._background_map.keys())
        self._bg_combo.configure(values=bg_values)
        self._bg_var.set(
            next(
                (k for k, v in self._background_map.items() if v == self._selected_background),
                bg_values[0],
            )
        )

        self._format_map = {
            self._translator.translate(f"formats.{item.value}"): item
            for item in OutputFormat
        }
        fmt_values = list(self._format_map.keys())
        self._format_combo.configure(values=fmt_values)
        self._format_var.set(
            next(
                (k for k, v in self._format_map.items() if v == self._selected_format),
                fmt_values[0],
            )
        )
        self._rebuild_showcase_pip_options()

    def _default_showcase_pip_for(
        self,
        display_mode: VisionSimulationMode,
    ) -> VisionSimulationMode:
        if display_mode != VisionSimulationMode.NORMAL:
            return VisionSimulationMode.NORMAL
        return deficiency_to_sim_mode(self._selected_deficiency)

    def _rebuild_showcase_pip_options(self) -> None:
        self._showcase_pip_map = {}
        pip_values: list[str] = []

        if self._showcase_display_mode != VisionSimulationMode.NORMAL:
            normal_lbl = self._translator.translate("deficiencies.normal")
            self._showcase_pip_map[normal_lbl] = VisionSimulationMode.NORMAL
            pip_values.append(normal_lbl)

        for cat in VisionCategory:
            cat_label = self._translator.translate(f"categories.{cat.value}")
            for item in VISION_CATEGORIES_MAP[cat]:
                mode = deficiency_to_sim_mode(item)
                if mode == self._showcase_display_mode:
                    continue
                item_label = self._translator.translate(f"deficiencies.{item.value}")
                display = f"[{cat_label}] {item_label}"
                self._showcase_pip_map[display] = mode
                pip_values.append(display)

        if self._selected_showcase_pip == self._showcase_display_mode:
            self._selected_showcase_pip = self._default_showcase_pip_for(
                self._showcase_display_mode
            )

        self._showcase_pip_combo.configure(values=pip_values)
        selected_lbl = next(
            (
                label
                for label, mode in self._showcase_pip_map.items()
                if mode == self._selected_showcase_pip
            ),
            pip_values[0],
        )
        self._showcase_pip_var.set(selected_lbl)
        self._selected_showcase_pip = self._showcase_pip_map[selected_lbl]

    def _sync_showcase_pip_visibility(self) -> None:
        if bool(self._showcase_var.get()):
            if not self._showcase_pip_frame.winfo_ismapped():
                self._showcase_pip_frame.pack(
                    fill="x", pady=(0, 6), before=self._export_btn_row
                )
        else:
            self._showcase_pip_frame.pack_forget()

    def _on_showcase_toggled(self) -> None:
        self._sync_showcase_pip_visibility()

    def _on_showcase_pip_selected(self, _event: object = None) -> None:
        self._selected_showcase_pip = self._showcase_pip_map[
            self._showcase_pip_var.get()
        ]
        self._showcase_pip_custom = True

    def update_showcase_display_mode(
        self,
        display_mode: VisionSimulationMode,
    ) -> None:
        """Exclude the active main display mode from the Showcase PiP selector."""
        display_changed = display_mode != self._showcase_display_mode
        self._showcase_display_mode = display_mode
        if (
            display_changed
            or not self._showcase_pip_custom
            or self._selected_showcase_pip == display_mode
        ):
            self._selected_showcase_pip = self._default_showcase_pip_for(display_mode)
            if display_changed:
                self._showcase_pip_custom = False
        self._rebuild_showcase_pip_options()

    def refresh_translations(self) -> None:
        """Update all labels, combobox entries, and buttons after a locale switch."""
        for lbl, key in self._section_labels:
            lbl.configure(text=self._translator.translate(key))
        for widget, key in self._text_widgets:
            widget.configure(text=self._translator.translate(key))
        if not self._has_video:
            self._file_var.set(self._translator.translate("controls.no_file"))
            self._status_lbl.configure(text=self._translator.translate("status.ready"))
        self._rebuild_combobox_mappings()
        self._sync_audio_checkbox_state()

    def _set_trim_enabled(self, enabled: bool) -> None:
        state_flag = ["!disabled"] if enabled else ["disabled"]
        for widget in self._trim_widgets:
            widget.state(state_flag)

    def _notify_params(self, _event: object = None) -> None:
        if not self._suppress_events:
            self._on_params_changed()

    def _on_deficiency_selected(self, _event: object = None) -> None:
        self._selected_deficiency = self._deficiency_map[self._deficiency_var.get()]
        self._notify_params()

    def _on_palette_selected(self, _event: object = None) -> None:
        self._selected_palette = self._palette_map[self._palette_var.get()]
        self._notify_params()

    def _on_bg_selected(self, _event: object = None) -> None:
        self._selected_background = self._background_map[self._bg_var.get()]
        self._notify_params()

    def _on_start_scale(self, _value: str) -> None:
        if self._suppress_events:
            return
        start_val = float(self._start_var.get())
        end_val = float(self._end_var.get())
        if start_val >= end_val:
            start_val = max(0.0, end_val - 0.1)
            self._start_var.set(start_val)
        self._start_text_var.set(f"{start_val:.2f}")

    def _on_end_scale(self, _value: str) -> None:
        if self._suppress_events:
            return
        start_val = float(self._start_var.get())
        end_val = float(self._end_var.get())
        if end_val <= start_val:
            end_val = min(self._video_duration, start_val + 0.1)
            self._end_var.set(end_val)
        self._end_text_var.set(f"{end_val:.2f}")

    def _on_start_entry(self, _event: tk.Event[ttk.Entry]) -> None:
        try:
            parsed = float(self._start_text_var.get())
        except ValueError:
            self._start_text_var.set(f"{float(self._start_var.get()):.2f}")
            return
        clamped = max(0.0, min(parsed, max(0.0, float(self._end_var.get()) - 0.1)))
        self._start_var.set(clamped)
        self._start_text_var.set(f"{clamped:.2f}")

    def _on_end_entry(self, _event: tk.Event[ttk.Entry]) -> None:
        try:
            parsed = float(self._end_text_var.get())
        except ValueError:
            self._end_text_var.set(f"{float(self._end_var.get()):.2f}")
            return
        min_end = min(self._video_duration, float(self._start_var.get()) + 0.1)
        clamped = max(min_end, min(parsed, self._video_duration))
        self._end_var.set(clamped)
        self._end_text_var.set(f"{clamped:.2f}")

    def _on_threshold_changed(self, _value: str) -> None:
        val = int(round(float(self._threshold_var.get())))
        self._threshold_var.set(val)
        self._thresh_val_label.configure(text=str(val))
        self._notify_params()

    def _on_min_radius_changed(self, _value: str) -> None:
        val = int(round(float(self._min_r_var.get())))
        self._min_r_var.set(val)
        self._min_r_lbl.configure(text=str(val))
        if val > int(self._max_r_var.get()):
            self._max_r_var.set(val)
            self._max_r_lbl.configure(text=str(val))
        self._notify_params()

    def _on_max_radius_changed(self, _value: str) -> None:
        val = int(round(float(self._max_r_var.get())))
        self._max_r_var.set(val)
        self._max_r_lbl.configure(text=str(val))
        if val < int(self._min_r_var.get()):
            self._min_r_var.set(val)
            self._min_r_lbl.configure(text=str(val))
        self._notify_params()

    def _on_density_changed(self, _value: str) -> None:
        val = round(float(self._density_var.get()), 2)
        self._density_var.set(val)
        self._density_lbl.configure(text=f"{val:.2f}")
        self._notify_params()

    def _on_jitter_changed(self, _value: str) -> None:
        val = round(float(self._jitter_var.get()), 2)
        self._jitter_var.set(val)
        self._jitter_lbl.configure(text=f"{val:.2f}")
        self._notify_params()

    def _randomize_seed(self) -> None:
        self._seed_var.set(secrets.randbelow(999999) + 1)
        self._notify_params()

    def _sync_audio_checkbox_state(self) -> None:
        if self._selected_format == OutputFormat.GIF:
            self._audio_check.state(["disabled"])
            self._audio_note_lbl.configure(
                text=self._translator.translate("controls.audio_gif_note")
            )
        else:
            self._audio_check.state(["!disabled"])
            self._audio_note_lbl.configure(text="")

    def _on_format_changed(self, _event: object = None) -> None:
        self._selected_format = self._format_map[self._format_var.get()]
        self._sync_audio_checkbox_state()

    def set_video_metadata(self, metadata: VideoMetadata) -> None:
        """Populate input path display and reset trim bounds for loaded video."""
        self._has_video = True
        self._suppress_events = True
        try:
            self._file_var.set(str(metadata.path))
            self._video_duration = metadata.duration_sec
            self._start_scale.configure(from_=0.0, to=metadata.duration_sec)
            self._end_scale.configure(from_=0.0, to=metadata.duration_sec)
            self._start_var.set(0.0)
            self._end_var.set(metadata.duration_sec)
            self._start_text_var.set("0.00")
            self._end_text_var.set(f"{metadata.duration_sec:.2f}")
            self._set_trim_enabled(True)
            self._render_btn.state(["!disabled"])
        finally:
            self._suppress_events = False

    def set_threshold(self, value: int) -> None:
        """Update threshold slider and label programmatically (e.g. after Otsu)."""
        clamped = max(0, min(255, value))
        self._suppress_events = True
        try:
            self._threshold_var.set(clamped)
            self._thresh_val_label.configure(text=str(clamped))
        finally:
            self._suppress_events = False
        self._on_params_changed()

    def set_exporting_state(self, exporting: bool, has_video: bool) -> None:
        """Toggle interactive controls while an FFmpeg export is in flight."""
        if exporting:
            self._browse_btn.state(["disabled"])
            self._render_btn.state(["disabled"])
            self._cancel_btn.state(["!disabled"])
        else:
            self._browse_btn.state(["!disabled"])
            self._render_btn.state(["!disabled"] if has_video else ["disabled"])
            self._cancel_btn.state(["disabled"])

    def set_progress(self, progress: ExportProgress) -> None:
        """Update progress bar percentage and monospace export status line."""
        pct = int(round(progress.fraction * 100.0))
        self._progress_var.set(progress.fraction * 100.0)
        if progress.stage == "finalizing":
            text = self._translator.translate("status.finalizing")
        else:
            text = self._translator.translate(
                "status.rendering",
                current=progress.current_frame,
                total=progress.total_frames,
                pct=pct,
                elapsed=progress.elapsed_sec,
            )
        self._status_lbl.configure(text=text)

    def reset_progress(self, status_text: str) -> None:
        """Reset progress bar to 0 and display a status string."""
        self._progress_var.set(0.0)
        self._status_lbl.configure(text=status_text)

    def get_output_format(self) -> OutputFormat:
        """Return selected OutputFormat enum."""
        return self._selected_format

    def get_keep_audio(self) -> bool:
        """Return whether original audio should be muxed into output."""
        return bool(self._keep_audio_var.get()) and (
            self._selected_format != OutputFormat.GIF
        )

    def get_showcase_mode(self) -> bool:
        """Return whether Technical Showcase Mode is enabled."""
        return bool(self._showcase_var.get())

    def get_showcase_pip_mode(self) -> VisionSimulationMode:
        """Return the selected Showcase PiP vision simulation mode."""
        return self._selected_showcase_pip

    def get_trim_window(self) -> tuple[float, float]:
        """Return validated (start_time, end_time) in seconds."""
        start_val = float(self._start_var.get())
        end_val = float(self._end_var.get())
        if end_val <= start_val:
            raise ValidationError("end_time must be greater than start_time")
        return start_val, end_val

    def build_render_config(self) -> RenderConfig:
        """Construct a validated RenderConfig from the current UI controls."""
        try:
            seed_val = int(self._seed_var.get())
        except (ValueError, tk.TclError) as exc:
            raise ValidationError("Seed must be an integer") from exc

        output_size = self._size_map[self._size_var.get()]
        return RenderConfig(
            deficiency=self._selected_deficiency,
            min_radius=int(self._min_r_var.get()),
            max_radius=int(self._max_r_var.get()),
            density=round(float(self._density_var.get()), 2),
            background=self._selected_background,
            output_size=output_size,
            threshold=int(self._threshold_var.get()),
            invert_mask=bool(self._invert_var.get()),
            seed=max(0, seed_val),
            palette_preset=self._selected_palette,
            inverse_mode=bool(self._inverse_var.get()),
            jitter_strength=round(float(self._jitter_var.get()), 2),
            dithering=bool(self._dither_var.get()),
        )

    def build_preset_payload(self) -> PresetPayload:
        """Build a PresetPayload representing all tunable encoder settings."""
        return PresetPayload(
            render=self.build_render_config(),
            output_format=self._selected_format,
            keep_audio=bool(self._keep_audio_var.get()),
            showcase_mode=bool(self._showcase_var.get()),
            showcase_pip_mode=(
                self._selected_showcase_pip
                if bool(self._showcase_var.get())
                else None
            ),
        )

    def apply_preset(self, payload: PresetPayload) -> None:
        """Populate UI widgets from a loaded PresetPayload and refresh preview."""
        r = payload.render
        self._suppress_events = True
        try:
            self._selected_deficiency = r.deficiency
            self._selected_palette = r.palette_preset
            self._selected_background = r.background
            self._selected_format = payload.output_format

            size_label = f"{r.output_size}x{r.output_size}"
            if size_label not in self._size_map:
                self._size_map[size_label] = r.output_size
                self._size_combo.configure(values=list(self._size_map.keys()))
            self._size_var.set(size_label)

            self._min_r_var.set(r.min_radius)
            self._min_r_lbl.configure(text=str(r.min_radius))
            self._max_r_var.set(r.max_radius)
            self._max_r_lbl.configure(text=str(r.max_radius))
            self._density_var.set(r.density)
            self._density_lbl.configure(text=f"{r.density:.2f}")
            self._jitter_var.set(r.jitter_strength)
            self._jitter_lbl.configure(text=f"{r.jitter_strength:.2f}")
            self._threshold_var.set(r.threshold)
            self._thresh_val_label.configure(text=str(r.threshold))
            self._seed_var.set(r.seed)
            self._invert_var.set(r.invert_mask)
            self._inverse_var.set(r.inverse_mode)
            self._dither_var.set(r.dithering)
            self._keep_audio_var.set(payload.keep_audio)
            self._showcase_var.set(payload.showcase_mode)
            if payload.showcase_pip_mode is not None:
                self._selected_showcase_pip = payload.showcase_pip_mode
                self._showcase_pip_custom = True
            else:
                self._showcase_pip_custom = False

            self._rebuild_combobox_mappings()
            self._sync_audio_checkbox_state()
            self._sync_showcase_pip_visibility()
        finally:
            self._suppress_events = False
        self._on_params_changed()

    def suggest_output_filename(self, input_path: Path) -> str:
        """Build a default output filename derived from input stem and selected format."""
        fmt = self._selected_format.value
        suffix = "_showcase" if self.get_showcase_mode() else "_ishihara"
        return f"{input_path.stem}{suffix}.{fmt}"

"""
Module: app
Description: Tabbed Tkinter window with live EN/ES toggle, Encoder, and Simulator.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add tabs, Image Simulator, live EN/ES toggle, presets, PNG/SVG export.
- 2026-12-10 [v2.1.0]: Sync active Showcase display/PiP simulation modes on UI changes.
"""

from __future__ import annotations

import logging
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from numpy.typing import NDArray

from ishihara_converter.config import AppConfig
from ishihara_converter.exporter import export_video
from ishihara_converter.i18n import Translator
from ishihara_converter.models import (
    BackgroundMode,
    ExportConfig,
    ExportError,
    ExportProgress,
    OutputFormat,
    RenderConfig,
    ValidationError,
    VideoMetadata,
    VisionSimulationMode,
    deficiency_to_sim_mode,
)
from ishihara_converter.presets import load_preset, save_preset
from ishihara_converter.renderer import IshiharaRenderer
from ishihara_converter.static_export import export_static_png, export_static_svg
from ishihara_converter.ui.controls_panel import ControlsPanel
from ishihara_converter.ui.preview_panel import PreviewPanel
from ishihara_converter.ui.simulator_panel import SimulatorPanel
from ishihara_converter.ui.theme import BG_ROOT, apply_dark_theme
from ishihara_converter.video_io import probe_video, read_frame_at_time

_QueueEvent = tuple[str, object]


class IshiharaApp(tk.Tk):
    """Desktop GUI application for Ishihara video encoding and color vision simulation."""

    def __init__(
        self,
        config: AppConfig,
        translator: Translator,
        logger: logging.Logger,
    ) -> None:
        super().__init__()
        self._config = config
        self._translator = translator
        self._logger = logger

        self.title(self._translator.translate("app.title"))
        self.geometry("1180x780")
        self.minsize(960, 650)
        apply_dark_theme(self)

        self._video_metadata: VideoMetadata | None = None
        self._cached_renderer: IshiharaRenderer | None = None
        self._cached_render_cfg: RenderConfig | None = None
        self._cached_source_frame: NDArray[np.uint8] | None = None
        self._cached_timestamp: float | None = None

        self._preview_after_id: str | None = None
        self._export_queue: queue.Queue[_QueueEvent] = queue.Queue()
        self._cancel_event: threading.Event | None = None
        self._export_thread: threading.Thread | None = None

        self._build_layout()
        self._update_language_buttons()
        self._sync_showcase_display_mode()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_layout(self) -> None:
        top_bar = ttk.Frame(self, style="TFrame", padding=(14, 10, 14, 6))
        top_bar.pack(fill="x")

        title_col = ttk.Frame(top_bar, style="TFrame")
        title_col.pack(side="left", fill="x", expand=True)

        self._app_title_lbl = ttk.Label(
            title_col,
            text=self._translator.translate("app.title"),
            style="RootTitle.TLabel",
        )
        self._app_title_lbl.pack(anchor="w")
        self._app_subtitle_lbl = ttk.Label(
            title_col,
            text=self._translator.translate("app.subtitle"),
            style="RootSubtitle.TLabel",
        )
        self._app_subtitle_lbl.pack(anchor="w")

        lang_frame = ttk.Frame(top_bar, style="TFrame")
        lang_frame.pack(side="right", anchor="n")
        self._en_btn = ttk.Button(
            lang_frame,
            text="EN",
            style="Lang.TButton",
            command=lambda: self.set_language("en"),
        )
        self._en_btn.pack(side="left", padx=(0, 2))
        self._es_btn = ttk.Button(
            lang_frame,
            text="ES",
            style="Lang.TButton",
            command=lambda: self.set_language("es"),
        )
        self._es_btn.pack(side="left")

        self._notebook = ttk.Notebook(self)
        self._notebook.pack(fill="both", expand=True, padx=14, pady=(2, 12))

        self._encoder_tab = ttk.Frame(self._notebook, style="TFrame", padding=(0, 8, 0, 0))
        self._encoder_tab.columnconfigure(0, weight=3)
        self._encoder_tab.columnconfigure(1, weight=2)
        self._encoder_tab.rowconfigure(0, weight=1)

        self._preview = PreviewPanel(
            self._encoder_tab,
            translator=self._translator,
            on_scrub=self._on_scrub_timestamp,
            on_toggle_simulation=self._on_toggle_simulation,
            on_export_static=self._on_export_static_plate,
        )
        self._preview.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        self._controls = ControlsPanel(
            self._encoder_tab,
            translator=self._translator,
            default_output_size=self._config.default_output_size,
            on_browse=self._on_browse_video,
            on_params_changed=self._schedule_preview_refresh,
            on_auto_threshold=self._on_auto_threshold,
            on_save_preset=self._on_save_preset,
            on_load_preset=self._on_load_preset,
            on_export=self._on_start_export,
            on_cancel=self._on_cancel_export,
        )
        self._controls.grid(row=0, column=1, sticky="nsew")

        self._simulator = SimulatorPanel(
            self._notebook,
            translator=self._translator,
        )

        self._notebook.add(
            self._encoder_tab,
            text=self._translator.translate("tabs.encoder"),
        )
        self._notebook.add(
            self._simulator,
            text=self._translator.translate("tabs.simulator"),
        )
        _ = BG_ROOT

    def _update_language_buttons(self) -> None:
        is_en = self._translator.locale == "en"
        self._en_btn.configure(style="LangActive.TButton" if is_en else "Lang.TButton")
        self._es_btn.configure(style="Lang.TButton" if is_en else "LangActive.TButton")

    def set_language(self, locale: str) -> None:
        """Dynamically switch UI language across header, tabs, encoder, and simulator."""
        if locale == self._translator.locale:
            return
        self._translator.set_locale(locale)
        self.title(self._translator.translate("app.title"))
        self._app_title_lbl.configure(text=self._translator.translate("app.title"))
        self._app_subtitle_lbl.configure(text=self._translator.translate("app.subtitle"))
        self._notebook.tab(
            self._encoder_tab,
            text=self._translator.translate("tabs.encoder"),
        )
        self._notebook.tab(
            self._simulator,
            text=self._translator.translate("tabs.simulator"),
        )
        self._preview.refresh_translations()
        self._controls.refresh_translations()
        self._simulator.refresh_translations()
        self._update_language_buttons()

    def load_video(self, path: Path) -> None:
        """Probe a video file, initialize controls, and render the initial preview."""
        metadata = probe_video(path)
        self._video_metadata = metadata
        self._cached_source_frame = None
        self._cached_timestamp = None

        self._controls.set_video_metadata(metadata)
        self._preview.set_video_metadata(metadata)
        self._controls.reset_progress(
            self._translator.translate(
                "status.loaded",
                name=metadata.path.name,
                width=metadata.width,
                height=metadata.height,
                fps=metadata.fps,
                duration=metadata.duration_sec,
            )
        )
        self.render_preview_now()

    def _on_browse_video(self) -> None:
        selected = filedialog.askopenfilename(
            title=self._translator.translate("dialogs.select_video_title"),
            filetypes=[
                ("Video files", "*.mp4 *.mov *.avi *.mkv"),
                ("All files", "*.*"),
            ],
        )
        if not selected:
            return
        try:
            self.load_video(Path(selected))
        except ValidationError as exc:
            self._logger.warning(
                "Failed to load video",
                extra={"context": {"path": selected, "error": str(exc)}},
            )
            messagebox.showerror(
                self._translator.translate("dialogs.validation_title"),
                str(exc),
            )

    def _on_scrub_timestamp(self, timestamp_sec: float) -> None:
        if self._video_metadata is None:
            return
        if self._preview_after_id is not None:
            self.after_cancel(self._preview_after_id)
        self._preview_after_id = self.after(
            40, lambda: self.render_preview_now(timestamp_sec)
        )

    def _resolve_showcase_display_mode(
        self,
        render_cfg: RenderConfig,
    ) -> VisionSimulationMode:
        if render_cfg.inverse_mode or self._preview.simulate_deficiency:
            return deficiency_to_sim_mode(render_cfg.deficiency)
        return VisionSimulationMode.NORMAL

    def _sync_showcase_display_mode(self) -> None:
        try:
            render_cfg = self._controls.build_render_config()
        except ValidationError:
            return
        self._controls.update_showcase_display_mode(
            self._resolve_showcase_display_mode(render_cfg)
        )

    def _on_toggle_simulation(self, _enabled: bool) -> None:
        self._sync_showcase_display_mode()
        self.render_preview_now()

    def _schedule_preview_refresh(self) -> None:
        self._sync_showcase_display_mode()
        if self._video_metadata is None:
            return
        if self._preview_after_id is not None:
            self.after_cancel(self._preview_after_id)
        self._preview_after_id = self.after(120, self.render_preview_now)

    def _get_or_build_renderer(self, cfg: RenderConfig) -> IshiharaRenderer:
        if self._cached_renderer is None or self._cached_render_cfg != cfg:
            self._cached_renderer = IshiharaRenderer(cfg)
            self._cached_render_cfg = cfg
        return self._cached_renderer

    def _get_source_frame(self, timestamp_sec: float) -> NDArray[np.uint8] | None:
        if self._video_metadata is None:
            return None
        rounded = round(timestamp_sec, 3)
        if (
            self._cached_source_frame is None
            or self._cached_timestamp != rounded
        ):
            self._cached_source_frame = read_frame_at_time(
                self._video_metadata.path, rounded
            )
            self._cached_timestamp = rounded
        return self._cached_source_frame

    def render_preview_now(self, timestamp_sec: float | None = None) -> None:
        """Synchronously render the preview frame for the active configuration."""
        self._preview_after_id = None
        if self._video_metadata is None:
            return
        try:
            render_cfg = self._controls.build_render_config()
            renderer = self._get_or_build_renderer(render_cfg)
            target_ts = (
                self._preview.current_time
                if timestamp_sec is None
                else timestamp_sec
            )
            frame = self._get_source_frame(target_ts)
            if frame is None:
                return
            use_bgra = render_cfg.background == BackgroundMode.TRANSPARENT
            frame_idx = int(round(target_ts * self._video_metadata.fps))
            rendered = renderer.render_frame(
                frame,
                simulate_deficiency=self._preview.simulate_deficiency,
                return_bgra=use_bgra,
                frame_index=frame_idx,
            )
            self._preview.set_plate_stats(
                renderer.mesh.dot_count, render_cfg.output_size
            )
            self._preview.update_frame(rendered)
        except ValidationError as exc:
            self._controls.reset_progress(
                self._translator.translate("status.error", message=str(exc))
            )

    def _on_auto_threshold(self) -> None:
        if self._video_metadata is None:
            return
        try:
            render_cfg = self._controls.build_render_config()
            renderer = self._get_or_build_renderer(render_cfg)
            frame = self._get_source_frame(self._preview.current_time)
            if frame is None:
                return
            otsu = renderer.suggest_otsu_threshold(frame)
            self._controls.set_threshold(otsu)
        except ValidationError as exc:
            messagebox.showerror(
                self._translator.translate("dialogs.validation_title"),
                str(exc),
            )

    def _on_export_static_plate(self) -> None:
        if self._video_metadata is None:
            return
        try:
            render_cfg = self._controls.build_render_config()
            renderer = self._get_or_build_renderer(render_cfg)
            target_ts = self._preview.current_time
            frame = self._get_source_frame(target_ts)
            if frame is None:
                return
        except ValidationError as exc:
            messagebox.showerror(
                self._translator.translate("dialogs.validation_title"),
                str(exc),
            )
            return

        default_name = f"{self._video_metadata.path.stem}_plate.png"
        save_path = filedialog.asksaveasfilename(
            title=self._translator.translate("dialogs.save_static_title"),
            initialdir=str(self._video_metadata.path.parent),
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("SVG vector", "*.svg")],
        )
        if not save_path:
            return

        out_path = Path(save_path)
        frame_idx = int(round(target_ts * self._video_metadata.fps))
        sim = self._preview.simulate_deficiency
        if out_path.suffix.lower() == ".svg":
            saved = export_static_svg(
                renderer, frame, out_path, simulate_deficiency=sim, frame_index=frame_idx
            )
        else:
            saved = export_static_png(
                renderer, frame, out_path, simulate_deficiency=sim, frame_index=frame_idx
            )
        self._controls.reset_progress(
            self._translator.translate("status.static_saved", name=saved.name)
        )

    def _on_save_preset(self) -> None:
        try:
            payload = self._controls.build_preset_payload()
        except ValidationError as exc:
            messagebox.showerror(
                self._translator.translate("dialogs.validation_title"),
                str(exc),
            )
            return

        save_path = filedialog.asksaveasfilename(
            title=self._translator.translate("dialogs.save_preset_title"),
            initialfile="ishihara_preset.json",
            defaultextension=".json",
            filetypes=[("JSON preset", "*.json")],
        )
        if not save_path:
            return
        saved = save_preset(Path(save_path), payload)
        self._controls.reset_progress(
            self._translator.translate("status.preset_saved", name=saved.name)
        )

    def _on_load_preset(self) -> None:
        selected = filedialog.askopenfilename(
            title=self._translator.translate("dialogs.load_preset_title"),
            filetypes=[("JSON preset", "*.json"), ("All files", "*.*")],
        )
        if not selected:
            return
        try:
            payload = load_preset(Path(selected))
            self._controls.apply_preset(payload)
            self._controls.reset_progress(
                self._translator.translate(
                    "status.preset_loaded", name=Path(selected).name
                )
            )
        except ValidationError as exc:
            messagebox.showerror(
                self._translator.translate("dialogs.validation_title"),
                str(exc),
            )

    def _on_start_export(self) -> None:
        if self._video_metadata is None:
            return
        if self._export_thread is not None and self._export_thread.is_alive():
            return

        try:
            render_cfg = self._controls.build_render_config()
            start_time, end_time = self._controls.get_trim_window()
        except ValidationError as exc:
            messagebox.showerror(
                self._translator.translate("dialogs.validation_title"),
                str(exc),
            )
            return

        fmt = self._controls.get_output_format()
        showcase = self._controls.get_showcase_mode()
        if (
            not showcase
            and render_cfg.background == BackgroundMode.TRANSPARENT
            and fmt == OutputFormat.MP4
        ):
            messagebox.showwarning(
                self._translator.translate("dialogs.validation_title"),
                self._translator.translate("dialogs.mp4_transparent_warning"),
            )

        default_name = self._controls.suggest_output_filename(
            self._video_metadata.path
        )
        ext = f".{fmt.value}"
        save_path = filedialog.asksaveasfilename(
            title=self._translator.translate("dialogs.save_video_title"),
            initialdir=str(self._video_metadata.path.parent),
            initialfile=default_name,
            defaultextension=ext,
            filetypes=[(fmt.value.upper(), f"*{ext}")],
        )
        if not save_path:
            return

        display_mode = self._resolve_showcase_display_mode(render_cfg)
        pip_mode = self._controls.get_showcase_pip_mode() if showcase else None
        export_cfg = ExportConfig(
            input_path=self._video_metadata.path,
            output_path=Path(save_path),
            output_format=fmt,
            start_time=start_time,
            end_time=end_time,
            keep_audio=self._controls.get_keep_audio(),
            render=render_cfg,
            showcase_mode=showcase,
            workers=0,
            showcase_display_mode=display_mode if showcase else None,
            showcase_pip_mode=pip_mode,
        )

        self._cancel_event = threading.Event()
        self._controls.set_exporting_state(exporting=True, has_video=True)
        self._export_thread = threading.Thread(
            target=self._run_export_worker,
            args=(export_cfg, self._cancel_event),
            daemon=True,
        )
        self._export_thread.start()
        self.after(50, self._poll_export_queue)

    def _run_export_worker(
        self,
        export_cfg: ExportConfig,
        cancel_event: threading.Event,
    ) -> None:
        try:
            output_path = export_video(
                export_cfg,
                ffmpeg_path=self._config.ffmpeg_path,
                logger=self._logger,
                progress_callback=lambda p: self._export_queue.put(("progress", p)),
                cancel_event=cancel_event,
            )
            self._export_queue.put(("done", output_path))
        except ExportError as exc:
            if cancel_event.is_set():
                self._export_queue.put(("cancelled", None))
            else:
                self._export_queue.put(("error", str(exc)))
        except Exception as exc:
            self._logger.exception(
                "Unexpected export failure",
                extra={"context": {"error": str(exc)}},
            )
            self._export_queue.put(("error", str(exc)))

    def _poll_export_queue(self) -> None:
        finished = False
        while True:
            try:
                kind, payload = self._export_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "progress" and isinstance(payload, ExportProgress):
                self._controls.set_progress(payload)
            elif kind == "done" and isinstance(payload, Path):
                finished = True
                self._controls.set_exporting_state(
                    exporting=False, has_video=self._video_metadata is not None
                )
                self._controls.reset_progress(
                    self._translator.translate("status.done", path=str(payload))
                )
                messagebox.showinfo(
                    self._translator.translate("dialogs.export_success_title"),
                    self._translator.translate(
                        "dialogs.export_success_body", path=str(payload)
                    ),
                )
            elif kind == "cancelled":
                finished = True
                self._controls.set_exporting_state(
                    exporting=False, has_video=self._video_metadata is not None
                )
                self._controls.reset_progress(
                    self._translator.translate("status.cancelled")
                )
            elif kind == "error":
                finished = True
                self._controls.set_exporting_state(
                    exporting=False, has_video=self._video_metadata is not None
                )
                self._controls.reset_progress(
                    self._translator.translate("status.error", message=str(payload))
                )
                messagebox.showerror(
                    self._translator.translate("dialogs.export_error_title"),
                    str(payload),
                )

        if not finished:
            self.after(50, self._poll_export_queue)

    def _on_cancel_export(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()

    def _on_close(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._preview_after_id is not None:
            self.after_cancel(self._preview_after_id)
        self.destroy()

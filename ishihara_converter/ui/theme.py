"""
Module: theme
Description: Dark-mode Zinc palette, ttk styles, and cross-platform mousewheel helpers.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add Notebook, Radiobutton, language toggle styles, and native scroll binding.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

BG_ROOT = "#09090b"
BG_SURFACE = "#18181b"
BG_CARD = "#1f1f23"
BG_INPUT = "#27272a"
BORDER_SUBTLE = "#3f3f46"
TEXT_PRIMARY = "#fafafa"
TEXT_SECONDARY = "#a1a1aa"
TEXT_MUTED = "#71717a"
ACCENT_PRIMARY = "#2563eb"
ACCENT_PRIMARY_ACTIVE = "#1d4ed8"
ACCENT_DANGER = "#dc2626"
ACCENT_DANGER_ACTIVE = "#b91c1c"
ACCENT_INFO = "#60a5fa"

FONT_TITLE = ("Segoe UI", 13, "bold")
FONT_SUBTITLE = ("Segoe UI", 9)
FONT_SECTION = ("Segoe UI", 10, "bold")
FONT_UI = ("Segoe UI", 9)
FONT_UI_BOLD = ("Segoe UI", 9, "bold")
FONT_MONO = ("Consolas", 9)
FONT_MONO_SMALL = ("Consolas", 8)


def bind_native_scroll(canvas: tk.Canvas, hover_target: tk.Misc) -> None:
    """Bind cross-platform mousewheel scrolling whenever pointer hovers over hover_target."""

    def _on_mousewheel(event: tk.Event[tk.Misc]) -> None:
        if getattr(event, "delta", 0) != 0:
            step = -1 if event.delta > 0 else 1
            canvas.yview_scroll(step, "units")

    def _on_linux_up(_event: tk.Event[tk.Misc]) -> None:
        canvas.yview_scroll(-1, "units")

    def _on_linux_down(_event: tk.Event[tk.Misc]) -> None:
        canvas.yview_scroll(1, "units")

    def _activate(_event: tk.Event[tk.Misc]) -> None:
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        canvas.bind_all("<Button-4>", _on_linux_up)
        canvas.bind_all("<Button-5>", _on_linux_down)

    def _deactivate(_event: tk.Event[tk.Misc]) -> None:
        canvas.unbind_all("<MouseWheel>")
        canvas.unbind_all("<Button-4>")
        canvas.unbind_all("<Button-5>")

    hover_target.bind("<Enter>", _activate)
    hover_target.bind("<Leave>", _deactivate)


def apply_dark_theme(root: tk.Tk) -> ttk.Style:
    """Apply the dark-mode Zinc palette and ttk styles to the root window."""
    root.configure(bg=BG_ROOT)
    root.option_add("*TCombobox*Listbox.background", BG_INPUT)
    root.option_add("*TCombobox*Listbox.foreground", TEXT_PRIMARY)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_PRIMARY)
    root.option_add("*TCombobox*Listbox.selectForeground", TEXT_PRIMARY)

    style = ttk.Style(root)
    style.theme_use("clam")

    style.configure("TFrame", background=BG_ROOT)
    style.configure("Surface.TFrame", background=BG_SURFACE)
    style.configure(
        "Card.TFrame",
        background=BG_CARD,
        bordercolor=BORDER_SUBTLE,
        borderwidth=1,
        relief="solid",
    )

    style.configure(
        "TNotebook",
        background=BG_ROOT,
        borderwidth=0,
        tabmargins=(2, 4, 2, 0),
    )
    style.configure(
        "TNotebook.Tab",
        background=BG_SURFACE,
        foreground=TEXT_SECONDARY,
        padding=(14, 6),
        font=FONT_UI_BOLD,
        borderwidth=0,
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", BG_CARD), ("active", BG_INPUT)],
        foreground=[("selected", TEXT_PRIMARY), ("active", TEXT_PRIMARY)],
    )

    style.configure(
        "RootTitle.TLabel",
        background=BG_ROOT,
        foreground=TEXT_PRIMARY,
        font=FONT_TITLE,
    )
    style.configure(
        "RootSubtitle.TLabel",
        background=BG_ROOT,
        foreground=TEXT_SECONDARY,
        font=FONT_SUBTITLE,
    )
    style.configure(
        "SectionTitle.TLabel",
        background=BG_CARD,
        foreground=TEXT_PRIMARY,
        font=FONT_SECTION,
    )
    style.configure(
        "Card.TLabel",
        background=BG_CARD,
        foreground=TEXT_SECONDARY,
        font=FONT_UI,
    )
    style.configure(
        "CardValue.TLabel",
        background=BG_CARD,
        foreground=TEXT_PRIMARY,
        font=FONT_MONO,
    )
    style.configure(
        "CardHint.TLabel",
        background=BG_CARD,
        foreground=TEXT_MUTED,
        font=FONT_MONO_SMALL,
    )
    style.configure(
        "Surface.TLabel",
        background=BG_SURFACE,
        foreground=TEXT_PRIMARY,
        font=FONT_UI,
    )
    style.configure(
        "Badge.TLabel",
        background=BG_INPUT,
        foreground=ACCENT_INFO,
        font=FONT_MONO_SMALL,
        padding=(6, 2),
    )
    style.configure(
        "Status.TLabel",
        background=BG_SURFACE,
        foreground=TEXT_SECONDARY,
        font=FONT_MONO_SMALL,
    )

    style.configure(
        "TEntry",
        fieldbackground=BG_INPUT,
        foreground=TEXT_PRIMARY,
        insertcolor=TEXT_PRIMARY,
        bordercolor=BORDER_SUBTLE,
        padding=4,
    )
    style.configure(
        "TSpinbox",
        fieldbackground=BG_INPUT,
        foreground=TEXT_PRIMARY,
        insertcolor=TEXT_PRIMARY,
        bordercolor=BORDER_SUBTLE,
        arrowcolor=TEXT_SECONDARY,
        padding=4,
    )
    style.configure(
        "TCombobox",
        fieldbackground=BG_INPUT,
        background=BG_INPUT,
        foreground=TEXT_PRIMARY,
        bordercolor=BORDER_SUBTLE,
        arrowcolor=TEXT_SECONDARY,
        padding=4,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", BG_INPUT)],
        foreground=[("readonly", TEXT_PRIMARY)],
        selectbackground=[("readonly", BG_INPUT)],
        selectforeground=[("readonly", TEXT_PRIMARY)],
    )

    style.configure(
        "Card.TCheckbutton",
        background=BG_CARD,
        foreground=TEXT_PRIMARY,
        font=FONT_UI,
    )
    style.map(
        "Card.TCheckbutton",
        background=[("active", BG_CARD)],
        foreground=[("disabled", TEXT_MUTED)],
    )
    style.configure(
        "Surface.TCheckbutton",
        background=BG_SURFACE,
        foreground=TEXT_PRIMARY,
        font=FONT_UI,
    )
    style.map(
        "Surface.TCheckbutton",
        background=[("active", BG_SURFACE)],
        foreground=[("disabled", TEXT_MUTED)],
    )

    style.configure(
        "Card.TRadiobutton",
        background=BG_CARD,
        foreground=TEXT_PRIMARY,
        font=FONT_UI,
    )
    style.map(
        "Card.TRadiobutton",
        background=[("active", BG_CARD)],
    )
    style.configure(
        "Surface.TRadiobutton",
        background=BG_SURFACE,
        foreground=TEXT_PRIMARY,
        font=FONT_UI,
    )
    style.map(
        "Surface.TRadiobutton",
        background=[("active", BG_SURFACE)],
    )

    style.configure(
        "TButton",
        background=BG_INPUT,
        foreground=TEXT_PRIMARY,
        bordercolor=BORDER_SUBTLE,
        font=FONT_UI,
        padding=(10, 5),
    )
    style.map(
        "TButton",
        background=[("active", BORDER_SUBTLE), ("disabled", BG_SURFACE)],
        foreground=[("disabled", TEXT_MUTED)],
    )

    style.configure(
        "Lang.TButton",
        background=BG_INPUT,
        foreground=TEXT_SECONDARY,
        bordercolor=BORDER_SUBTLE,
        font=FONT_MONO_SMALL,
        padding=(8, 4),
    )
    style.map(
        "Lang.TButton",
        background=[("active", BORDER_SUBTLE)],
        foreground=[("active", TEXT_PRIMARY)],
    )
    style.configure(
        "LangActive.TButton",
        background=ACCENT_PRIMARY,
        foreground=TEXT_PRIMARY,
        bordercolor=ACCENT_PRIMARY,
        font=FONT_MONO_SMALL,
        padding=(8, 4),
    )
    style.map(
        "LangActive.TButton",
        background=[("active", ACCENT_PRIMARY_ACTIVE)],
    )

    style.configure(
        "Primary.TButton",
        background=ACCENT_PRIMARY,
        foreground=TEXT_PRIMARY,
        bordercolor=ACCENT_PRIMARY,
        font=FONT_UI_BOLD,
        padding=(12, 6),
    )
    style.map(
        "Primary.TButton",
        background=[("active", ACCENT_PRIMARY_ACTIVE), ("disabled", BG_INPUT)],
        foreground=[("disabled", TEXT_MUTED)],
    )

    style.configure(
        "Danger.TButton",
        background=ACCENT_DANGER,
        foreground=TEXT_PRIMARY,
        bordercolor=ACCENT_DANGER,
        font=FONT_UI,
        padding=(10, 6),
    )
    style.map(
        "Danger.TButton",
        background=[("active", ACCENT_DANGER_ACTIVE), ("disabled", BG_INPUT)],
        foreground=[("disabled", TEXT_MUTED)],
    )

    style.configure(
        "Horizontal.TScale",
        background=BG_CARD,
        troughcolor=BG_INPUT,
        bordercolor=BORDER_SUBTLE,
    )
    style.configure(
        "Surface.Horizontal.TScale",
        background=BG_SURFACE,
        troughcolor=BG_INPUT,
        bordercolor=BORDER_SUBTLE,
    )
    style.configure(
        "Horizontal.TProgressbar",
        background=ACCENT_PRIMARY,
        troughcolor=BG_INPUT,
        bordercolor=BORDER_SUBTLE,
    )
    style.configure(
        "Vertical.TScrollbar",
        background=BORDER_SUBTLE,
        troughcolor=BG_ROOT,
        bordercolor=BG_ROOT,
        arrowcolor=TEXT_SECONDARY,
        relief="flat",
    )
    style.map("Vertical.TScrollbar", background=[("active", TEXT_MUTED)])
    return style

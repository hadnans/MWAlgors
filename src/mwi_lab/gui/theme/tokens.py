"""Design tokens: palettes, spacing, type scale and radii.

Single source of colour, spacing and type values for every theme. No widget
or QSS code lives here; `qss.py` and `icons.py` consume these tables.
"""

from __future__ import annotations

from typing import Literal

ThemeName = Literal["dark", "light", "high_contrast"]
DensityName = Literal["compact", "comfortable"]

TOKENS = {
    "grid_px": 8,
    "radius_px": 6,
    "radius_sm": 4,
    "radius_md": 6,
    "font_family": '"Segoe UI", "Inter", "Arial", sans-serif',
    "mono_family": '"Consolas", "Cascadia Mono", monospace',
    "font_size_pt": 10,
    "font_xs": 9,
    "font_sm": 10,
    "font_md": 11,
    "font_lg": 13,
    "font_xl": 16,
    "space_1": 4,
    "space_2": 8,
    "space_3": 12,
    "space_4": 16,
    "space_5": 20,
    "space_6": 24,
}

# Colour-blind-safe Okabe-Ito curve palette
COLORBLIND_CURVE_PALETTE = [
    "#38BDF8",  # sky blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#94A3B8",  # slate
]

PALETTES: dict[ThemeName, dict[str, str]] = {
    "dark": {
        "bg_window": "#11161D",
        "bg_surface": "#18202A",
        "bg_card": "#1D2633",
        "bg_input": "#131922",
        "bg_sidebar": "#151C25",
        "border": "#2B3647",
        "border_hover": "#3D4D63",
        "text": "#E6EDF5",
        "text_muted": "#94A3B8",
        "accent": "#0D9488",
        "accent_hover": "#14B8A6",
        "accent_pressed": "#0F766E",
        "accent_text": "#FFFFFF",
        "success": "#22C55E",
        "warning": "#F59E0B",
        "error": "#EF4444",
        "plot_bg": "#11161D",
        "plot_fg": "#E6EDF5",
        "selection_bg": "#153E3B",
        "header_bg": "#212B38",
    },
    "light": {
        "bg_window": "#F4F6F9",
        "bg_surface": "#FFFFFF",
        "bg_card": "#FFFFFF",
        "bg_input": "#F9FAFB",
        "bg_sidebar": "#EBF0F5",
        "border": "#D1D9E4",
        "border_hover": "#94A3B8",
        "text": "#0F172A",
        "text_muted": "#475569",
        "accent": "#0F766E",
        "accent_hover": "#0D9488",
        "accent_pressed": "#115E59",
        "accent_text": "#FFFFFF",
        "success": "#15803D",
        "warning": "#B45309",
        "error": "#DC2626",
        "plot_bg": "#FFFFFF",
        "plot_fg": "#0F172A",
        "selection_bg": "#CCFBF1",
        "header_bg": "#F1F5F9",
    },
    "high_contrast": {
        "bg_window": "#000000",
        "bg_surface": "#0A0A0A",
        "bg_card": "#121212",
        "bg_input": "#000000",
        "bg_sidebar": "#000000",
        "border": "#FFFFFF",
        "border_hover": "#FFFF00",
        "text": "#FFFFFF",
        "text_muted": "#D4D4D4",
        "accent": "#00E5FF",
        "accent_hover": "#5CF2FF",
        "accent_pressed": "#00B8CC",
        "accent_text": "#000000",
        "success": "#00FF00",
        "warning": "#FFFF00",
        "error": "#FF3B3B",
        "plot_bg": "#000000",
        "plot_fg": "#FFFFFF",
        "selection_bg": "#003B40",
        "header_bg": "#121212",
    },
}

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
    "radius_px": 7,
    "radius_sm": 4,
    "radius_md": 7,
    "radius_lg": 10,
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

# `border_input` outlines controls (3:1 on cards), `border` only separates areas. `accent` is a fill for
# `accent_text`; `accent_fg` is the accent as text. tests/test_gui_theme.py checks the contrast of each pair.
PALETTES: dict[ThemeName, dict[str, str]] = {
    "dark": {
        "bg_window": "#11161D",
        "bg_surface": "#171E28",
        "bg_card": "#1A222D",
        "bg_input": "#121821",
        "bg_sidebar": "#151C25",
        "border": "#2B3647",
        "border_input": "#5F7088",
        "border_hover": "#7F92AB",
        "text": "#E6EDF5",
        "text_muted": "#9FB0C3",
        "text_disabled": "#66768A",
        "bg_disabled": "#1F2834",
        "bg_hover": "#253040",
        "accent": "#0C7F76",
        "accent_hover": "#14B8A6",
        "accent_pressed": "#0A655E",
        "accent_text": "#FFFFFF",
        "accent_fg": "#2DD4BF",
        "success": "#34D07F",
        "success_bg": "#15302A",
        "warning": "#F5B041",
        "warning_bg": "#35291A",
        "error": "#FF7B7B",
        "error_bg": "#3A2026",
        "error_solid": "#C62F2F",
        "plot_bg": "#11161D",
        "plot_fg": "#C9D5E3",
        "selection_bg": "#17393A",
        "header_bg": "#1F2935",
        "rail_bg": "#0C1118",
        "rail_fg": "#93A5BA",
        "rail_hover": "#1B2633",
        "scroll_handle": "#445468",
        "scroll_hover": "#627690",
    },
    "light": {
        "bg_window": "#EAEFF5",
        "bg_surface": "#FFFFFF",
        "bg_card": "#FFFFFF",
        "bg_input": "#FFFFFF",
        "bg_sidebar": "#F6F8FB",
        "border": "#C8D3E0",
        "border_input": "#7D8DA3",
        "border_hover": "#55677F",
        "text": "#0E1726",
        "text_muted": "#46566C",
        "text_disabled": "#76859A",
        "bg_disabled": "#E9EDF3",
        "bg_hover": "#E6EDF5",
        "accent": "#0B6E69",
        "accent_hover": "#0D827B",
        "accent_pressed": "#08524E",
        "accent_text": "#FFFFFF",
        "accent_fg": "#0A635E",
        "success": "#136C37",
        "success_bg": "#DFF3E6",
        "warning": "#8F4A06",
        "warning_bg": "#FDF0D9",
        "error": "#B91C1C",
        "error_bg": "#FDE7E7",
        "error_solid": "#B91C1C",
        "plot_bg": "#FFFFFF",
        "plot_fg": "#26344A",
        "selection_bg": "#D3EEEA",
        "header_bg": "#F1F5F9",
        "rail_bg": "#FFFFFF",
        "rail_fg": "#46566C",
        "rail_hover": "#E6EDF5",
        "scroll_handle": "#A3B1C3",
        "scroll_hover": "#74869D",
    },
    "high_contrast": {
        "bg_window": "#000000",
        "bg_surface": "#0A0A0A",
        "bg_card": "#121212",
        "bg_input": "#000000",
        "bg_sidebar": "#000000",
        "border": "#FFFFFF",
        "border_input": "#FFFFFF",
        "border_hover": "#FFFF00",
        "text": "#FFFFFF",
        "text_muted": "#D4D4D4",
        "text_disabled": "#A0A0A0",
        "bg_disabled": "#1A1A1A",
        "bg_hover": "#2A2A2A",
        "accent": "#00E5FF",
        "accent_hover": "#5CF2FF",
        "accent_pressed": "#00B8CC",
        "accent_text": "#000000",
        "accent_fg": "#00E5FF",
        "success": "#00FF00",
        "success_bg": "#002B00",
        "warning": "#FFFF00",
        "warning_bg": "#2B2B00",
        "error": "#FF6B6B",
        "error_bg": "#330000",
        "error_solid": "#C40000",
        "plot_bg": "#000000",
        "plot_fg": "#FFFFFF",
        "selection_bg": "#003B40",
        "header_bg": "#121212",
        "rail_bg": "#000000",
        "rail_fg": "#FFFFFF",
        "rail_hover": "#2A2A2A",
        "scroll_handle": "#FFFFFF",
        "scroll_hover": "#FFFF00",
    },
}

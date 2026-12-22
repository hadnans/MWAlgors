"""QSS stylesheet generation, split by widget family.

`build_qss(theme, density)` concatenates the per-family blocks below. Every
new shell selector from the redesign plan (activity bar, project tree,
document tabs, command bar, workflow stepper) lives here too, so no other
module ever calls `setStyleSheet()` with a literal colour.
"""

from __future__ import annotations

from .tokens import PALETTES, TOKENS, DensityName, ThemeName


def _density_scale(density: DensityName) -> float:
    return 1.0 if density == "comfortable" else 0.75


def _qss_base(c: dict[str, str]) -> str:
    return f"""
    QMainWindow, QWidget {{
        background-color: {c['bg_window']};
        color: {c['text']};
        font-family: {TOKENS['font_family']};
        font-size: {TOKENS['font_size_pt']}pt;
    }}

    QMenuBar {{
        background-color: {c['bg_surface']};
        border-bottom: 1px solid {c['border']};
        padding: 2px 6px;
    }}
    QMenuBar::item {{
        padding: 4px 10px;
        border-radius: 4px;
    }}
    QMenuBar::item:selected {{
        background-color: {c['selection_bg']};
    }}
    QMenu {{
        background-color: {c['bg_surface']};
        border: 1px solid {c['border']};
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 20px;
        border-radius: 4px;
    }}
    QMenu::item:selected {{
        background-color: {c['accent']};
        color: {c['accent_text']};
    }}

    QDockWidget {{
        titlebar-close-icon: none;
        font-weight: 600;
    }}
    QDockWidget::title {{
        background-color: {c['header_bg']};
        border-bottom: 1px solid {c['border']};
        padding: 5px 8px;
    }}

    QSplitter::handle {{
        background-color: {c['border']};
        width: 2px;
        height: 2px;
    }}

    QScrollArea {{
        border: none;
        background-color: transparent;
    }}
    """


def _qss_inputs(c: dict[str, str], r: int, pad: int) -> str:
    return f"""
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background-color: {c['bg_input']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        padding: {max(2, pad - 1)}px 6px;
        min-height: 20px;
    }}
    QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
        border-color: {c['border_hover']};
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border: 1.5px solid {c['accent']};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 22px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {c['bg_surface']};
        color: {c['text']};
        selection-background-color: {c['accent']};
        selection-color: {c['accent_text']};
        border: 1px solid {c['border']};
    }}

    QPlainTextEdit, QTextEdit {{
        background-color: {c['bg_input']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        padding: 6px;
        font-family: {TOKENS['mono_family']};
        font-size: 9.5pt;
    }}

    QTableWidget, QListWidget {{
        background-color: {c['bg_input']};
        alternate-background-color: {c['bg_surface']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        gridline-color: {c['border']};
    }}
    QHeaderView::section {{
        background-color: {c['header_bg']};
        color: {c['text']};
        border: none;
        border-bottom: 1px solid {c['border']};
        border-right: 1px solid {c['border']};
        padding: 5px 8px;
        font-weight: 600;
    }}

    QCheckBox {{
        spacing: 8px;
        background-color: transparent;
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        border: 1px solid {c['border']};
        background-color: {c['bg_input']};
    }}
    QCheckBox::indicator:checked {{
        background-color: {c['accent']};
        border-color: {c['accent']};
    }}

    QGroupBox {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        margin-top: 14px;
        padding: 12px 12px 10px 12px;
        font-weight: 600;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 12px;
        padding: 0 6px;
        color: {c['text']};
        background-color: {c['bg_card']};
        border-radius: 4px;
    }}

    QLabel {{
        background-color: transparent;
    }}
    QLabel[role="muted"] {{
        color: {c['text_muted']};
        font-size: 9.5pt;
    }}
    QLabel[role="section_header"], QLabel[role="section"] {{
        font-size: 13pt;
        font-weight: 700;
        color: {c['text']};
    }}
    QLabel[role="title"] {{
        font-size: {TOKENS['font_lg']}pt;
        font-weight: 600;
        color: {c['text']};
    }}
    QLabel[role="caption"] {{
        font-size: {TOKENS['font_xs']}pt;
        color: {c['text_muted']};
    }}
    QLabel[role="metric_value"] {{
        font-family: {TOKENS['mono_family']};
        font-size: {TOKENS['font_lg']}pt;
        font-weight: 700;
        color: {c['text']};
    }}
    QLabel[role="metric_label"] {{
        font-size: {TOKENS['font_xs']}pt;
        color: {c['text_muted']};
    }}
    QLabel[role="status_pill"] {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        padding: 2px 8px;
        font-size: 9pt;
    }}
    QLabel[severity="Valid"], QLabel[severity="success"] {{
        color: {c['success']};
        border-color: {c['success']};
    }}
    QLabel[severity="Warning"], QLabel[severity="warning"] {{
        color: {c['warning']};
        border-color: {c['warning']};
    }}
    QLabel[severity="Critical"], QLabel[severity="error"] {{
        color: {c['error']};
        border-color: {c['error']};
    }}
    """


def _qss_buttons(c: dict[str, str], r: int, pad: int) -> str:
    return f"""
    QPushButton {{
        background-color: transparent;
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        padding: {pad}px 14px;
        min-height: 26px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: {c['bg_surface']};
        border-color: {c['accent']};
    }}
    QPushButton:pressed {{
        background-color: {c['selection_bg']};
    }}
    QPushButton:disabled {{
        color: {c['text_muted']};
        border-color: {c['border']};
        opacity: 0.5;
    }}

    QPushButton[variant="primary"] {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        border: 1px solid {c['accent']};
        font-weight: 600;
    }}
    QPushButton[variant="primary"]:hover {{
        background-color: {c['accent_hover']};
        border-color: {c['accent_hover']};
    }}
    QPushButton[variant="primary"]:pressed {{
        background-color: {c['accent_pressed']};
    }}
    QPushButton[variant="primary"]:disabled {{
        background-color: {c['border']};
        color: {c['text_muted']};
        border-color: {c['border']};
    }}

    QPushButton[variant="danger"] {{
        background-color: transparent;
        color: {c['error']};
        border: 1px solid {c['error']};
        font-weight: 600;
    }}
    QPushButton[variant="danger"]:hover {{
        background-color: {c['error']};
        color: #FFFFFF;
    }}

    QToolButton#PlotCornerBtn {{
        background-color: {c['bg_card']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 4px;
        padding: 2px 6px;
        font-size: 9pt;
    }}
    QToolButton#PlotCornerBtn:hover {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        border-color: {c['accent']};
    }}
    """


def _qss_tabs(c: dict[str, str], r: int) -> str:
    return f"""
    QTabWidget::pane {{
        border: 1px solid {c['border']};
        border-radius: {r}px;
        background-color: {c['bg_window']};
    }}
    QTabBar::tab {{
        background-color: {c['bg_surface']};
        color: {c['text_muted']};
        border: 1px solid {c['border']};
        border-bottom: none;
        padding: 6px 14px;
        margin-right: 2px;
        border-top-left-radius: {r}px;
        border-top-right-radius: {r}px;
    }}
    QTabBar::tab:selected {{
        background-color: {c['bg_card']};
        color: {c['text']};
        font-weight: 600;
    }}

    QTabWidget#DocumentTabs::pane {{
        border: none;
        background-color: {c['bg_window']};
    }}
    QTabBar#DocumentTabs::tab {{
        background-color: {c['bg_surface']};
        color: {c['text_muted']};
        border: 1px solid {c['border']};
        border-bottom: none;
        padding: 6px 12px;
        margin-right: 1px;
    }}
    QTabBar#DocumentTabs::tab:selected {{
        background-color: {c['bg_window']};
        color: {c['text']};
        border-bottom: 2px solid {c['accent']};
        font-weight: 600;
    }}
    """


def _qss_docks(c: dict[str, str], r: int) -> str:
    return f"""
    QFrame#DetachedPlaceholder {{
        background-color: {c['bg_surface']};
        border: 1px dashed {c['border_hover']};
        border-radius: {r}px;
    }}
    """


def _qss_tree(c: dict[str, str], r: int) -> str:
    return f"""
    QListWidget#SidebarNav {{
        background-color: {c['bg_sidebar']};
        border: none;
        border-right: 1px solid {c['border']};
        padding: 8px 6px;
        outline: 0;
        font-size: 10pt;
    }}
    QListWidget#SidebarNav::item {{
        padding: 8px 10px;
        margin: 2px 0px;
        border-radius: {r}px;
        color: {c['text_muted']};
    }}
    QListWidget#SidebarNav::item:hover {{
        background-color: {c['bg_card']};
        color: {c['text']};
    }}
    QListWidget#SidebarNav::item:selected {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        font-weight: 600;
    }}

    QTreeView#ProjectTree {{
        background-color: {c['bg_sidebar']};
        border: none;
        outline: 0;
        font-size: 10pt;
    }}
    QTreeView#ProjectTree::item {{
        padding: 4px 4px;
        border-radius: {r}px;
        color: {c['text']};
    }}
    QTreeView#ProjectTree::item:hover {{
        background-color: {c['bg_card']};
    }}
    QTreeView#ProjectTree::item:selected {{
        background-color: {c['accent']};
        color: {c['accent_text']};
    }}
    """


def _qss_activity_bar(c: dict[str, str]) -> str:
    return f"""
    QWidget#ActivityBar {{
        background-color: {c['bg_sidebar']};
        border-right: 1px solid {c['border']};
    }}
    QToolButton#ActivityButton {{
        background-color: transparent;
        border: none;
        border-radius: 4px;
        color: {c['text_muted']};
        padding: 8px;
    }}
    QToolButton#ActivityButton:hover {{
        background-color: {c['bg_card']};
        color: {c['text']};
    }}
    QToolButton#ActivityButton[active="true"] {{
        background-color: {c['selection_bg']};
        color: {c['accent']};
        border-left: 2px solid {c['accent']};
    }}
    """


def _qss_status(c: dict[str, str]) -> str:
    return f"""
    QStatusBar {{
        background-color: {c['bg_surface']};
        border-top: 1px solid {c['border']};
        padding: 2px 8px;
    }}
    QStatusBar::item {{
        border: none;
    }}
    QProgressBar {{
        border: 1px solid {c['border']};
        border-radius: 4px;
        background-color: {c['bg_input']};
        text-align: center;
        max-height: 14px;
    }}
    QProgressBar::chunk {{
        background-color: {c['accent']};
        border-radius: 3px;
    }}
    QLabel[role="led"] {{
        border-radius: 6px;
        background-color: {c['success']};
    }}
    QLabel[role="led"][state="busy"] {{
        background-color: {c['warning']};
    }}
    QLabel[role="led"][state="error"] {{
        background-color: {c['error']};
    }}
    QFrame#Toast {{
        background-color: {c['bg_card']};
        border: 1px solid {c['accent']};
        border-radius: 8px;
    }}
    """


def _qss_stepper(c: dict[str, str], r: int) -> str:
    return f"""
    QWidget#WorkflowStepper {{
        background-color: {c['bg_surface']};
        border-bottom: 1px solid {c['border']};
    }}
    QLabel#StepChip {{
        border-radius: {r}px;
        padding: 3px 10px;
        font-size: 9pt;
        border: 1px solid {c['border']};
        color: {c['text_muted']};
    }}
    QLabel#StepChip[state="done"] {{
        border-color: {c['success']};
        color: {c['success']};
    }}
    QLabel#StepChip[state="current"] {{
        border-color: {c['accent']};
        color: {c['accent']};
        font-weight: 600;
        background-color: {c['selection_bg']};
    }}
    QLabel#StepChip[state="blocked"] {{
        border-color: {c['error']};
        color: {c['error']};
    }}
    QLabel#StepChip[state="optional"] {{
        border-style: dashed;
    }}
    """


def _qss_command_bar(c: dict[str, str]) -> str:
    return f"""
    QToolBar {{
        background-color: {c['bg_surface']};
        border-bottom: 1px solid {c['border']};
        spacing: 6px;
        padding: 4px 8px;
    }}
    QToolBar#CommandBar {{
        background-color: {c['bg_surface']};
        border-bottom: 1px solid {c['border']};
        spacing: 6px;
        padding: 4px 10px;
    }}
    """


def build_qss(theme: ThemeName, density: DensityName = "comfortable") -> str:
    """Generate the complete application QSS stylesheet for the given theme."""
    c = PALETTES[theme]
    r = TOKENS["radius_px"]
    scale = _density_scale(density)
    pad = max(2, round(4 * scale))
    return "\n".join(
        [
            _qss_base(c),
            _qss_inputs(c, r, pad),
            _qss_buttons(c, r, pad),
            _qss_tabs(c, r),
            _qss_docks(c, r),
            _qss_tree(c, r),
            _qss_activity_bar(c),
            _qss_status(c),
            _qss_stepper(c, r),
            _qss_command_bar(c),
        ]
    )

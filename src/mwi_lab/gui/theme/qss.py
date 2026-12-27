"""QSS stylesheet generation, split by widget family.

`build_qss(theme, density)` concatenates the per-family blocks below. Every
shell selector (activity bar, project tree, document tabs, command bar,
workflow stepper, tutorial card) lives here too, so no other module ever
calls `setStyleSheet()` with a literal colour.

Containers have no background of their own: the window colour comes from the
palette, and only cards, bars and inputs paint over it. A plain layout widget
inside a card therefore never shows as a patch of another colour.
"""

from __future__ import annotations

from .assets import asset_url, icon_url
from .tokens import PALETTES, TOKENS, DensityName, ThemeName


def _density_scale(density: DensityName) -> float:
    return 1.0 if density == "comfortable" else 0.75


def _rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r}, {g}, {b}, {round(alpha * 255)})"


def _qss_base(c: dict[str, str], r: int) -> str:
    return f"""
    QWidget {{
        color: {c['text']};
        font-family: {TOKENS['font_family']};
        font-size: {TOKENS['font_size_pt']}pt;
    }}
    QMainWindow, QDialog {{
        background-color: {c['bg_window']};
    }}
    QToolTip {{
        background-color: {c['bg_card']};
        color: {c['text']};
        border: 1px solid {c['border_input']};
        padding: 5px 7px;
    }}

    QMenuBar {{
        background-color: {c['bg_surface']};
        padding: 2px 6px;
    }}
    QMenuBar::item {{
        padding: 4px 10px;
        border-radius: 5px;
        background-color: transparent;
    }}
    QMenuBar::item:selected {{
        background-color: {c['bg_hover']};
    }}
    QMenu {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border_input']};
        padding: 5px;
    }}
    QMenu::item {{
        padding: 6px 26px 6px 12px;
        border-radius: 5px;
    }}
    QMenu::item:selected {{
        background-color: {c['selection_bg']};
        color: {c['text']};
    }}
    QMenu::item:disabled {{
        color: {c['text_disabled']};
    }}
    QMenu::icon {{
        padding-left: 8px;
    }}
    QMenu::separator {{
        height: 1px;
        background-color: {c['border']};
        margin: 5px 8px;
    }}

    QDockWidget {{
        titlebar-close-icon: none;
        font-weight: 600;
    }}
    QDockWidget::title {{
        background-color: {c['bg_surface']};
        border-bottom: 1px solid {c['border']};
        padding: 7px 10px;
    }}
    QMainWindow::separator {{
        background-color: {c['border']};
        width: 1px;
        height: 1px;
    }}
    QMainWindow::separator:hover {{
        background-color: {c['accent_fg']};
    }}

    QSplitter::handle {{
        background-color: transparent;
    }}
    QSplitter::handle:horizontal {{
        width: 6px;
    }}
    QSplitter::handle:vertical {{
        height: 6px;
    }}
    QSplitter::handle:hover {{
        background-color: {c['selection_bg']};
    }}

    QScrollArea {{
        border: none;
        background-color: transparent;
    }}
    QScrollArea > QWidget > QWidget {{
        background-color: transparent;
    }}

    QScrollBar:vertical {{
        background-color: transparent;
        width: 12px;
        margin: 0;
    }}
    QScrollBar:horizontal {{
        background-color: transparent;
        height: 12px;
        margin: 0;
    }}
    QScrollBar::handle {{
        background-color: {c['scroll_handle']};
        border-radius: 4px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        min-height: 32px;
    }}
    QScrollBar::handle:horizontal {{
        min-width: 32px;
    }}
    QScrollBar::handle:hover, QScrollBar::handle:pressed {{
        background-color: {c['scroll_hover']};
    }}
    QScrollBar::add-line, QScrollBar::sub-line {{
        width: 0;
        height: 0;
        border: none;
        background: none;
    }}
    QScrollBar::add-page, QScrollBar::sub-page {{
        background: none;
    }}
    QAbstractScrollArea::corner {{
        background: transparent;
        border: none;
    }}
    """


def _qss_inputs(c: dict[str, str], r: int, pad: int) -> str:
    fg, off = c["text_muted"], c["text_disabled"]
    return f"""
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background-color: {c['bg_input']};
        color: {c['text']};
        border: 1px solid {c['border_input']};
        border-radius: {r}px;
        padding: {max(2, pad - 1)}px 7px;
        min-height: 20px;
        selection-background-color: {c['accent']};
        selection-color: {c['accent_text']};
    }}
    QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
        border-color: {c['border_hover']};
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border-color: {c['accent_fg']};
    }}
    QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
        background-color: {c['bg_disabled']};
        color: {off};
        border-color: {c['border']};
    }}

    QSpinBox, QDoubleSpinBox {{
        padding-right: 20px;
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 20px;
        border: none;
        border-top-right-radius: {r}px;
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: 20px;
        border: none;
        border-bottom-right-radius: {r}px;
    }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background-color: {c['selection_bg']};
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: {asset_url('up', fg)};
        width: 11px;
        height: 11px;
    }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: {asset_url('down', fg)};
        width: 11px;
        height: 11px;
    }}
    QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled,
    QSpinBox::up-arrow:off, QDoubleSpinBox::up-arrow:off {{
        image: {asset_url('up', off)};
    }}
    QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled,
    QSpinBox::down-arrow:off, QDoubleSpinBox::down-arrow:off {{
        image: {asset_url('down', off)};
    }}

    QComboBox::drop-down {{
        border: none;
        width: 24px;
    }}
    QComboBox::down-arrow {{
        image: {asset_url('down', fg)};
        width: 14px;
        height: 14px;
    }}
    QComboBox::down-arrow:disabled {{
        image: {asset_url('down', off)};
    }}
    QComboBox QAbstractItemView {{
        background-color: {c['bg_card']};
        color: {c['text']};
        selection-background-color: {c['selection_bg']};
        selection-color: {c['text']};
        border: 1px solid {c['border_input']};
        outline: 0;
    }}

    QPlainTextEdit, QTextEdit {{
        background-color: {c['bg_input']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        padding: 6px;
        font-family: {TOKENS['mono_family']};
        font-size: 9.5pt;
        selection-background-color: {c['accent']};
        selection-color: {c['accent_text']};
    }}

    QTableView, QListView, QTreeView {{
        background-color: {c['bg_input']};
        alternate-background-color: {c['bg_sidebar']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        gridline-color: {c['border']};
        selection-background-color: {c['selection_bg']};
        selection-color: {c['text']};
        outline: 0;
    }}
    QListView::item, QTreeView::item {{
        padding: 3px 4px;
        border-radius: 5px;
    }}
    QListView::item:hover, QTreeView::item:hover {{
        background-color: {c['bg_hover']};
    }}
    QTableView::item:selected, QListView::item:selected, QTreeView::item:selected {{
        background-color: {c['selection_bg']};
        color: {c['text']};
    }}
    QHeaderView {{
        background-color: {c['header_bg']};
    }}
    QHeaderView::section {{
        background-color: {c['header_bg']};
        color: {c['text_muted']};
        border: none;
        border-bottom: 1px solid {c['border']};
        border-right: 1px solid {c['border']};
        padding: 5px 8px;
        font-weight: 600;
    }}
    QTableCornerButton::section {{
        background-color: {c['header_bg']};
        border: none;
    }}

    QCheckBox, QRadioButton {{
        spacing: 8px;
        background-color: transparent;
    }}
    QCheckBox:disabled, QRadioButton:disabled {{
        color: {off};
    }}
    QCheckBox::indicator, QAbstractItemView::indicator, QGroupBox::indicator {{
        width: 15px;
        height: 15px;
        border-radius: 4px;
        border: 1px solid {c['border_input']};
        background-color: {c['bg_input']};
    }}
    QRadioButton::indicator {{
        width: 13px;
        height: 13px;
        border-radius: 7px;
        border: 1px solid {c['border_input']};
        background-color: {c['bg_input']};
    }}
    QCheckBox::indicator:hover, QRadioButton::indicator:hover {{
        border-color: {c['accent_fg']};
    }}
    QCheckBox::indicator:checked, QAbstractItemView::indicator:checked, QGroupBox::indicator:checked {{
        background-color: {c['accent']};
        border-color: {c['accent']};
        image: {asset_url('check', c['accent_text'])};
    }}
    QCheckBox::indicator:indeterminate, QAbstractItemView::indicator:indeterminate {{
        background-color: {c['accent']};
        border-color: {c['accent']};
        image: {asset_url('dash', c['accent_text'])};
    }}
    QRadioButton::indicator:checked {{
        border: 4px solid {c['accent']};
        width: 7px;
        height: 7px;
    }}
    QCheckBox::indicator:disabled {{
        background-color: {c['bg_disabled']};
        border-color: {c['border']};
    }}
    QCheckBox::indicator:checked:disabled {{
        image: {asset_url('check', off)};
    }}

    QSlider::groove:horizontal {{
        height: 4px;
        border-radius: 2px;
        background-color: {c['scroll_handle']};
    }}
    QSlider::sub-page:horizontal {{
        border-radius: 2px;
        background-color: {c['accent']};
    }}
    QSlider::handle:horizontal {{
        width: 14px;
        height: 14px;
        margin: -5px 0;
        border-radius: 7px;
        background-color: {c['accent']};
    }}
    QSlider::handle:horizontal:hover {{
        background-color: {c['accent_hover']};
    }}
    QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{
        background-color: {c['scroll_handle']};
    }}

    QGroupBox {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border']};
        border-radius: {TOKENS['radius_lg']}px;
        margin-top: 0px;
        padding: 26px 6px 6px 6px;
        font-weight: 600;
    }}
    QGroupBox::title {{
        subcontrol-origin: border;
        subcontrol-position: top left;
        padding: 10px 14px 0px 14px;
        color: {c['text']};
        background-color: transparent;
    }}
    """


def _qss_labels(c: dict[str, str], r: int) -> str:
    return f"""
    QLabel {{
        background-color: transparent;
    }}
    QLabel[role="muted"] {{
        color: {c['text_muted']};
        font-size: 9.5pt;
    }}
    QLabel[role="section_header"], QLabel[role="section"] {{
        font-size: 14pt;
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
    QFrame#MetricTile {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
    }}
    QLabel[role="metric_value"] {{
        font-size: {TOKENS['font_lg']}pt;
        font-weight: 700;
        color: {c['text']};
    }}
    QLabel[role="metric_label"] {{
        font-size: {TOKENS['font_xs']}pt;
        color: {c['text_muted']};
    }}
    QLabel[role="status_pill"] {{
        background-color: {c['header_bg']};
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

    QFrame#run_bar {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border']};
        border-radius: {TOKENS['radius_lg']}px;
    }}
    QFrame#metric_card {{
        background-color: {c['header_bg']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
    }}
    """


def _qss_buttons(c: dict[str, str], r: int, pad: int) -> str:
    return f"""
    QPushButton, QToolButton {{
        background-color: {c['bg_card']};
        color: {c['text']};
        border: 1px solid {c['border_input']};
        border-radius: {r}px;
    }}
    QPushButton {{
        padding: {pad}px 14px;
        min-height: 22px;
        font-weight: 600;
    }}
    QToolButton {{
        padding: 4px 10px;
        font-weight: 600;
    }}
    QToolButton::menu-indicator {{
        image: none;
    }}
    QPushButton:hover, QToolButton:hover {{
        background-color: {c['bg_hover']};
        border-color: {c['border_hover']};
    }}
    QPushButton:focus, QToolButton:focus {{
        border-color: {c['accent_fg']};
    }}
    QPushButton:pressed, QToolButton:pressed,
    QPushButton:checked, QToolButton:checked {{
        background-color: {c['selection_bg']};
        border-color: {c['accent_fg']};
        color: {c['accent_fg']};
    }}
    QPushButton:disabled, QToolButton:disabled {{
        background-color: {c['bg_disabled']};
        color: {c['text_disabled']};
        border-color: {c['border']};
    }}

    QPushButton[variant="primary"] {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        border-color: {c['accent']};
    }}
    QPushButton[variant="primary"]:hover {{
        background-color: {c['accent_pressed']};
        border-color: {c['accent_pressed']};
    }}
    QPushButton[variant="primary"]:focus {{
        border-color: {c['text']};
    }}
    QPushButton[variant="primary"]:disabled {{
        background-color: {c['bg_disabled']};
        color: {c['text_disabled']};
        border-color: {c['border']};
    }}

    QPushButton[variant="danger"] {{
        color: {c['error']};
        border-color: {c['error']};
    }}
    QPushButton[variant="danger"]:hover {{
        background-color: {c['error_solid']};
        color: #FFFFFF;
    }}
    QPushButton[variant="danger"]:disabled {{
        color: {c['text_disabled']};
        border-color: {c['border']};
    }}

    QPushButton[variant="ghost"] {{
        background-color: transparent;
        border-color: transparent;
        padding: 3px 9px;
    }}
    QPushButton[variant="ghost"]:hover {{
        background-color: {c['bg_hover']};
    }}
    QPushButton[variant="ghost"]:focus {{
        border-color: {c['accent_fg']};
    }}
    QPushButton[variant="ghost"]:checked {{
        background-color: {c['selection_bg']};
        color: {c['accent_fg']};
    }}
    QPushButton[variant="ghost"]:disabled {{
        background-color: transparent;
        border-color: transparent;
    }}

    QToolButton#PlotCornerBtn {{
        border-color: {c['border']};
        border-radius: 5px;
        padding: 1px 6px;
        font-size: 9pt;
        font-weight: 400;
    }}
    QToolButton#PlotCornerBtn[text=""] {{
        padding: 0px;
        border-color: transparent;
        background-color: transparent;
    }}
    QToolButton#PlotCornerBtn[text=""]:checked {{
        background-color: {c['selection_bg']};
    }}
    QLabel#StatusLed {{
        font-size: 5pt;
    }}
    QTabBar::scroller {{
        width: 84px;
    }}
    QToolButton#PlotCornerBtn::menu-indicator {{
        image: none;
    }}
    QToolButton#PlotCornerBtn:hover {{
        background-color: {c['selection_bg']};
        border-color: {c['accent_fg']};
    }}
    """


def _qss_tabs(c: dict[str, str], r: int) -> str:
    return f"""
    QTabWidget::pane {{
        border: none;
        border-top: 1px solid {c['border']};
        background-color: transparent;
    }}
    QTabBar {{
        qproperty-drawBase: 0;
        background-color: transparent;
    }}
    QTabBar::tab {{
        background-color: transparent;
        color: {c['text_muted']};
        border: none;
        border-bottom: 2px solid transparent;
        padding: 7px 12px 6px 12px;
        margin-right: 2px;
        font-weight: 600;
    }}
    QTabBar::tab:hover {{
        color: {c['text']};
        background-color: {c['bg_hover']};
        border-top-left-radius: {r}px;
        border-top-right-radius: {r}px;
    }}
    QTabBar::tab:selected {{
        color: {c['accent_fg']};
        border-bottom: 2px solid {c['accent_fg']};
    }}
    QTabBar::tab:disabled {{
        color: {c['text_disabled']};
    }}
    """


def _qss_docks(c: dict[str, str], r: int) -> str:
    return f"""
    QFrame#DetachedPlaceholder {{
        background-color: {c['bg_surface']};
        border: 1px dashed {c['border_input']};
        border-radius: {r}px;
    }}
    """


def _qss_tree(c: dict[str, str], r: int) -> str:
    return f"""
    QTreeView#ProjectTree {{
        background-color: {c['bg_sidebar']};
        border: none;
        border-radius: 0;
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
    QStatusBar QLabel[role="status_pill"] {{
        background-color: transparent;
        border: none;
        color: {c['text_muted']};
        padding: 2px 6px;
    }}
    QProgressBar {{
        border: none;
        border-radius: 5px;
        background-color: {c['bg_disabled']};
        color: {c['text']};
        text-align: center;
        max-height: 14px;
        font-size: 8pt;
    }}
    QProgressBar::chunk {{
        background-color: {c['accent_hover']};
        border-radius: 5px;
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
        border: 1px solid {c['accent_fg']};
        border-radius: {TOKENS['radius_lg']}px;
    }}
    """


def _qss_stepper(c: dict[str, str], r: int) -> str:
    return f"""
    QLabel#StepChip {{
        border-radius: 11px;
        padding: 3px 11px;
        font-size: 9pt;
        font-weight: 600;
        border: 1px solid {c['border']};
        color: {c['text_muted']};
        background-color: {c['bg_surface']};
    }}
    QLabel#StepChip:hover {{
        border-color: {c['border_hover']};
    }}
    QLabel#StepChip[state="done"] {{
        border-color: {c['success_bg']};
        color: {c['success']};
        background-color: {c['success_bg']};
    }}
    QLabel#StepChip[state="weak"] {{
        border: 2px solid {c['warning']};
        color: {c['warning']};
    }}
    QLabel#StepChip[state="current"] {{
        border-color: {c['accent']};
        color: {c['accent_text']};
        background-color: {c['accent']};
    }}
    QLabel#StepChip[state="optional"] {{
        border: 1px dashed {c['border_input']};
    }}
    QFrame#NextStepBar {{
        background-color: {c['selection_bg']};
        border: none;
        border-radius: {r}px;
    }}
    QFrame#NextStepBar QPushButton {{
        padding: 1px 12px;
    }}
    QFrame#NextStepBar QToolButton {{
        background-color: transparent;
        border-color: transparent;
    }}
    QFrame#NextStepBar QToolButton:hover {{
        border-color: {c['accent_fg']};
    }}
    """


def _qss_command_bar(c: dict[str, str]) -> str:
    return f"""
    QToolBar {{
        background-color: {c['bg_surface']};
        border: none;
        spacing: 6px;
        padding: 2px 8px;
    }}
    QToolBar#CommandBar {{
        border-top: 1px solid {c['border']};
        border-bottom: 1px solid {c['border']};
        spacing: 4px;
        padding: 4px 8px;
    }}
    QToolBar#NextStepToolbar {{
        border-bottom: 1px solid {c['border']};
        padding: 2px 8px 6px 8px;
    }}
    QToolBar::separator {{
        background-color: {c['border']};
        width: 1px;
        margin: 5px 6px;
    }}
    QToolBar > QToolButton {{
        background-color: transparent;
        border-color: transparent;
        padding: 5px;
    }}
    QToolBar > QToolButton:hover {{
        background-color: {c['bg_hover']};
    }}
    QToolBar > QToolButton:disabled {{
        background-color: transparent;
        border-color: transparent;
    }}
    """


def _qss_tutorial(c: dict[str, str], r: int) -> str:
    # Slightly see-through, so the page behind stays recognisable; the text itself is opaque.
    return f"""
    QFrame#TutorialCard {{
        background-color: {_rgba(c['bg_card'], 0.88)};
        border: 1px solid {c['accent_fg']};
        border-radius: 14px;
    }}
    QFrame#TutorialCard[hover="true"] {{
        background-color: {_rgba(c['bg_card'], 0.97)};
    }}
    QFrame#TutorialCard QLabel[role="muted"] {{
        color: {c['text']};
    }}
    QFrame#TutorialCard QTextBrowser {{
        font-family: {TOKENS['font_family']};
        background-color: transparent;
        border: none;
        border-top: 1px solid {c['border']};
        border-radius: 0;
        padding: 4px 0px;
    }}
    """


def _qss_dialogs(c: dict[str, str], r: int) -> str:
    return f"""
    QTextBrowser#ReadingText {{
        font-family: {TOKENS['font_family']};
        font-size: {TOKENS['font_size_pt']}pt;
        background-color: transparent;
        border: none;
        padding: 6px 0px;
    }}
    QLabel#DialogIcon {{
        background-color: {c['selection_bg']};
        border-radius: {TOKENS['radius_lg']}px;
    }}
    QLabel[role="dialog_title"] {{
        font-size: {TOKENS['font_lg']}pt;
        font-weight: 700;
        color: {c['text']};
    }}
    QLabel[role="card_title"] {{
        font-weight: 600;
        color: {c['text']};
    }}
    QFrame#DialogCard {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border']};
        border-radius: {TOKENS['radius_lg']}px;
    }}
    QFrame#Notice {{
        background-color: {c['selection_bg']};
        border: none;
        border-radius: {r}px;
    }}
    QFrame#Notice[kind="error"] {{
        background-color: {c['error_bg']};
    }}
    QFrame#Notice[kind="warning"] {{
        background-color: {c['warning_bg']};
    }}
    QFrame#Notice[kind="success"] {{
        background-color: {c['success_bg']};
    }}
    QLabel#KeyCap {{
        background-color: {c['header_bg']};
        color: {c['text']};
        border: 1px solid {c['border_input']};
        border-bottom-width: 2px;
        border-radius: {TOKENS['radius_sm']}px;
        padding: 1px 7px;
        font-size: 8.5pt;
        font-weight: 600;
    }}
    QDialog#CommandPalette {{
        background-color: transparent;
    }}
    QFrame#PaletteFrame {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border_input']};
        border-radius: 12px;
    }}
    QFrame#PaletteFrame QLineEdit {{
        background-color: transparent;
        border: none;
        border-radius: 0;
        padding: 6px 4px;
        font-size: {TOKENS['font_lg']}pt;
    }}
    QFrame#PaletteFrame QListView {{
        background-color: transparent;
        border: none;
        border-top: 1px solid {c['border']};
        border-bottom: 1px solid {c['border']};
        border-radius: 0;
    }}
    QTabWidget#CalibrationPages::pane {{
        border: none;
    }}
    QListView#MethodList {{
        background-color: transparent;
        border: none;
    }}
    QListView#MethodList::item {{
        padding: 8px 8px;
        border-radius: {r}px;
    }}
    QListView#MethodList::item:selected {{
        background-color: {c['selection_bg']};
        color: {c['accent_fg']};
    }}
    QMessageBox {{
        messagebox-information-icon: {icon_url('info', c['accent_fg'])};
        messagebox-question-icon: {icon_url('help-circle', c['accent_fg'])};
        messagebox-warning-icon: {icon_url('alert-triangle', c['warning'])};
        messagebox-critical-icon: {icon_url('x-circle', c['error'])};
    }}
    QMessageBox QPushButton:default, QInputDialog QPushButton:default {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        border-color: {c['accent']};
    }}
    QMessageBox QPushButton:default:hover, QInputDialog QPushButton:default:hover {{
        background-color: {c['accent_pressed']};
        border-color: {c['accent_pressed']};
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
            _qss_base(c, r),
            _qss_inputs(c, r, pad),
            _qss_labels(c, r),
            _qss_buttons(c, r, pad),
            _qss_tabs(c, r),
            _qss_docks(c, r),
            _qss_tree(c, r),
            _qss_status(c),
            _qss_stepper(c, r),
            _qss_command_bar(c),
            _qss_tutorial(c, r),
            _qss_dialogs(c, r),
        ]
    )

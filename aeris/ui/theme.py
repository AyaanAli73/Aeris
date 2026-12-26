"""AERIS desktop UI design tokens and stylesheet builder.

Pure standard-library module so theme tokens can be inspected and tested
without requiring Qt or a display server.
"""

from __future__ import annotations

# Minimum and default desktop window sizes (logical pixels).
MIN_WINDOW_WIDTH = 960
MIN_WINDOW_HEIGHT = 600
DEFAULT_WINDOW_WIDTH = 1366
DEFAULT_WINDOW_HEIGHT = 768

# Navigation rail constraints.
NAV_RAIL_MIN_WIDTH = 168
NAV_RAIL_MAX_WIDTH = 210

# Right status panel constraints.
STATUS_PANEL_MIN_WIDTH = 232
STATUS_PANEL_MAX_WIDTH = 300

# AERIS colour palette (dark camera workspace, high-contrast status panel, teal accent).
COLOR_BG_WINDOW = "#0F1419"
COLOR_BG_NAV = "#151C23"
COLOR_BG_CAMERA = "#0A0E12"
COLOR_BG_CARD = "#1A232C"
COLOR_BG_STATUS = "#161E26"
COLOR_BORDER = "#2B3744"

COLOR_TEXT_PRIMARY = "#F1F5F9"
COLOR_TEXT_SECONDARY = "#A3B3C2"
COLOR_TEXT_MUTED = "#7B8C9D"

COLOR_ACCENT_TEAL = "#14B8A6"
COLOR_ACCENT_TEAL_HOVER = "#2DD4BF"
COLOR_ACCENT_TEAL_SUBTLE = "#133233"

COLOR_STATE_PAUSED = "#F59E0B"
COLOR_STATE_OFF = "#94A3B8"
COLOR_STATE_ON = "#14B8A6"

COLOR_STOP_BG = "#DC2626"
COLOR_STOP_BG_HOVER = "#EF4444"
COLOR_STOP_TEXT = "#FFFFFF"

FONT_FAMILY = '"Segoe UI", "Inter", system-ui, sans-serif'


def build_stylesheet() -> str:
    """Return the Qt Style Sheet (QSS) for the AERIS dashboard."""
    return f"""
QMainWindow, QWidget#RootWidget {{
    background-color: {COLOR_BG_WINDOW};
    color: {COLOR_TEXT_PRIMARY};
    font-family: {FONT_FAMILY};
    font-size: 13px;
}}

QFrame#NavRail {{
    background-color: {COLOR_BG_NAV};
    border-right: 1px solid {COLOR_BORDER};
}}

QLabel#BrandTitle {{
    color: {COLOR_ACCENT_TEAL};
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 1px;
}}

QLabel#BrandSubtitle {{
    color: {COLOR_TEXT_SECONDARY};
    font-size: 11px;
}}

QPushButton[class="nav-button"] {{
    background-color: transparent;
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 10px 12px;
    text-align: left;
    font-size: 13px;
    font-weight: 500;
}}

QPushButton[class="nav-button"]:hover {{
    background-color: {COLOR_BG_CARD};
    border-color: {COLOR_BORDER};
}}

QPushButton[class="nav-button"]:checked {{
    background-color: {COLOR_ACCENT_TEAL_SUBTLE};
    border-color: {COLOR_ACCENT_TEAL};
    color: {COLOR_TEXT_PRIMARY};
    font-weight: 600;
}}

QPushButton[class="nav-button"]:focus {{
    border: 2px solid {COLOR_ACCENT_TEAL_HOVER};
}}

QFrame#CameraPanel {{
    background-color: {COLOR_BG_CAMERA};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
}}

QFrame#PageCard {{
    background-color: {COLOR_BG_CARD};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
}}

QLabel#PreviewTitle {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: 16px;
    font-weight: 600;
}}

QLabel#PreviewDetail {{
    color: {COLOR_TEXT_SECONDARY};
    font-size: 13px;
}}

QLabel#CameraBadge {{
    background-color: {COLOR_BG_CARD};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 4px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
}}

QFrame#StatusPanel {{
    background-color: {COLOR_BG_STATUS};
    border-left: 1px solid {COLOR_BORDER};
}}

QLabel#PanelHeading {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: 15px;
    font-weight: 600;
}}

QLabel#StatusKey {{
    color: {COLOR_TEXT_SECONDARY};
    font-size: 12px;
}}

QLabel#StatusValue {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: 13px;
    font-weight: 600;
}}

QLabel#SessionStateValue {{
    color: {COLOR_STATE_PAUSED};
    font-size: 15px;
    font-weight: 700;
}}

QPushButton#StopButton {{
    background-color: {COLOR_STOP_BG};
    color: {COLOR_STOP_TEXT};
    border: 2px solid transparent;
    border-radius: 6px;
    padding: 12px 16px;
    font-size: 14px;
    font-weight: 700;
}}

QPushButton#StopButton:hover {{
    background-color: {COLOR_STOP_BG_HOVER};
}}

QPushButton#StopButton:focus {{
    border: 2px solid {COLOR_TEXT_PRIMARY};
}}

QLabel#MutedNote {{
    color: {COLOR_TEXT_MUTED};
    font-size: 11px;
}}

QComboBox#CameraCombo {{
    background-color: {COLOR_BG_CARD};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 28px;
}}

QComboBox#CameraCombo:focus {{
    border: 2px solid {COLOR_ACCENT_TEAL_HOVER};
}}

QPushButton#PrimaryButton {{
    background-color: {COLOR_ACCENT_TEAL};
    color: #042F2E;
    border: 2px solid transparent;
    border-radius: 6px;
    padding: 7px 14px;
    font-weight: 700;
}}

QPushButton#PrimaryButton:hover {{
    background-color: {COLOR_ACCENT_TEAL_HOVER};
}}

QPushButton#PrimaryButton:focus {{
    border: 2px solid {COLOR_TEXT_PRIMARY};
}}

QPushButton#SecondaryButton {{
    background-color: {COLOR_BG_CARD};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 6px;
    padding: 7px 12px;
    font-weight: 600;
}}

QPushButton#SecondaryButton:hover {{
    border-color: {COLOR_ACCENT_TEAL};
}}

QPushButton#SecondaryButton:focus {{
    border: 2px solid {COLOR_ACCENT_TEAL_HOVER};
}}

QPlainTextEdit#KeyboardDraftEdit {{
    background-color: {COLOR_BG_CAMERA};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 16px;
}}

QPlainTextEdit#KeyboardDraftEdit:focus {{
    border: 2px solid {COLOR_ACCENT_TEAL_HOVER};
}}

QPushButton[class="kb-key"] {{
    background-color: {COLOR_BG_CARD};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
    font-size: 15px;
    font-weight: 600;
    padding: 6px;
}}

QPushButton[class="kb-key"]:hover {{
    border-color: {COLOR_ACCENT_TEAL};
    background-color: #212D38;
}}

QPushButton[class="kb-key"]:focus,
QPushButton[class="kb-key"][selected="true"] {{
    border: 2px solid {COLOR_ACCENT_TEAL_HOVER};
    background-color: {COLOR_ACCENT_TEAL_SUBTLE};
    font-size: 20px;
}}

QPushButton#KbInsertButton {{
    background-color: {COLOR_ACCENT_TEAL};
    color: #042F2E;
    border: 2px solid transparent;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 700;
    padding: 8px 14px;
}}

QPushButton#KbInsertButton:focus {{
    border: 2px solid {COLOR_TEXT_PRIMARY};
}}

QPushButton#KbCancelButton {{
    background-color: {COLOR_STOP_BG};
    color: {COLOR_STOP_TEXT};
    border: 2px solid transparent;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 700;
    padding: 8px 14px;
}}

QPushButton#KbCancelButton:focus {{
    border: 2px solid {COLOR_TEXT_PRIMARY};
}}

QFrame#StatusStripOverlay {{
    background-color: {COLOR_BG_CARD};
    border: 1px solid {COLOR_BORDER};
    border-radius: 10px;
    color: {COLOR_TEXT_PRIMARY};
    font-family: {FONT_FAMILY};
}}

QLabel#StripStateBadge {{
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 12px;
    font-weight: 700;
}}

QPushButton#StripStopButton {{
    background-color: {COLOR_STOP_BG};
    color: {COLOR_STOP_TEXT};
    border: 2px solid transparent;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 700;
    padding: 4px 12px;
}}

QPushButton#StripStopButton:focus {{
    border: 2px solid {COLOR_TEXT_PRIMARY};
}}
"""

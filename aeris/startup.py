"""Non-interactive Phase 1 startup report and CLI entry point."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from aeris.config import AerisSettings, load_settings
from aeris.control.session import Session, create_session

PHASE_LABEL = "Phase 1"


@dataclass(frozen=True)
class StartupReport:
    """Structured startup status with no presentation or device side effects."""

    phase: str
    settings: AerisSettings
    session: Session
    config_path: str | None
    fallback_used: bool
    warning: str | None


def build_startup_report(path: str | Path | None = None) -> StartupReport:
    """Build a structured startup report from optional explicit config path."""
    settings, warning = load_settings(path)
    session = create_session(settings)
    return StartupReport(
        phase=PHASE_LABEL,
        settings=settings,
        session=session,
        config_path=str(path) if path is not None else None,
        fallback_used=warning is not None,
        warning=warning,
    )


def _on_off(flag: bool) -> str:
    return "ON" if flag else "OFF"


def format_startup_report(report: StartupReport) -> str:
    """Render readable startup status strictly from effective state."""
    hand_text = report.session.selected_hand or "None selected"
    lines = [
        f"AERIS | {report.phase}",
        f"State: {report.session.state.value}",
        f"Practice mode: {_on_off(report.settings.practice_mode)}",
        f"Camera: {_on_off(report.settings.camera_enabled)}",
        f"Microphone: {_on_off(report.settings.microphone_enabled)}",
        f"Cloud: {_on_off(report.settings.cloud_enabled)}",
        f"Desktop output: {_on_off(report.settings.desktop_output_enabled)}",
        f"Hand: {hand_text}",
    ]
    if report.fallback_used:
        lines.append("Configuration: Fallback to safe defaults")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aeris",
        description="AERIS Phase 1 safe startup check (local, paused, no devices).",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        metavar="PATH",
        help="Path to an explicit UTF-8 JSON configuration file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, display startup status, and return an exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        report = build_startup_report(args.config_path)
    except Exception as exc:  # noqa: BLE001
        print(
            f"Error: Unrecoverable startup failure ({type(exc).__name__}).",
            file=sys.stderr,
        )
        return 1

    if report.warning:
        print(report.warning, file=sys.stderr)

    print(format_startup_report(report))
    return 0

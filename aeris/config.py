"""Typed Phase 1 configuration loading and strict validation.

Uses only the Python standard library and performs no device, network, or
file-writing operations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

SUPPORTED_SCHEMA_VERSION = 1
ALLOWED_PREFERRED_HANDS = ("auto", "left", "right")

_SAFETY_POLICIES: dict[str, bool] = {
    "practice_mode": True,
    "camera_enabled": False,
    "microphone_enabled": False,
    "cloud_enabled": False,
    "desktop_output_enabled": False,
}

_BOOLEAN_KEYS = (
    "practice_mode",
    "camera_enabled",
    "microphone_enabled",
    "cloud_enabled",
    "desktop_output_enabled",
    "mirror_preview",
)


@dataclass(frozen=True)
class AerisSettings:
    """Immutable Phase 1 preferences and safety flags."""

    schema_version: int = SUPPORTED_SCHEMA_VERSION
    practice_mode: bool = True
    camera_enabled: bool = False
    microphone_enabled: bool = False
    cloud_enabled: bool = False
    desktop_output_enabled: bool = False
    mirror_preview: bool = True
    preferred_hand: str = "auto"


DEFAULT_SETTINGS = AerisSettings()
SUPPORTED_KEYS = frozenset(f.name for f in fields(AerisSettings))


def _fallback(category: str, detail: str, correction: str) -> tuple[AerisSettings, str]:
    warning = (
        f"Warning [{category}]: {detail} {correction} "
        "Safe defaults were used instead."
    )
    return DEFAULT_SETTINGS, warning


def _validate_and_build(data: Any) -> tuple[AerisSettings, str | None]:
    if not isinstance(data, dict):
        return _fallback(
            "invalid_config_type",
            f"Top-level JSON value must be an object, got {type(data).__name__}.",
            "Provide a JSON object matching config.example.json.",
        )

    unknown_keys = sorted(str(k) for k in data.keys() if k not in SUPPORTED_KEYS)
    if unknown_keys:
        joined = ", ".join(unknown_keys)
        return _fallback(
            "unknown_keys",
            f"Unsupported configuration key(s): {joined}.",
            "Remove unsupported keys (active state cannot be persisted).",
        )

    merged: dict[str, Any] = {
        "schema_version": DEFAULT_SETTINGS.schema_version,
        "practice_mode": DEFAULT_SETTINGS.practice_mode,
        "camera_enabled": DEFAULT_SETTINGS.camera_enabled,
        "microphone_enabled": DEFAULT_SETTINGS.microphone_enabled,
        "cloud_enabled": DEFAULT_SETTINGS.cloud_enabled,
        "desktop_output_enabled": DEFAULT_SETTINGS.desktop_output_enabled,
        "mirror_preview": DEFAULT_SETTINGS.mirror_preview,
        "preferred_hand": DEFAULT_SETTINGS.preferred_hand,
    }

    if "schema_version" in data:
        version = data["schema_version"]
        if isinstance(version, bool) or not isinstance(version, int):
            return _fallback(
                "invalid_schema_version",
                "schema_version must be integer 1.",
                "Set schema_version to 1.",
            )
        if version != SUPPORTED_SCHEMA_VERSION:
            return _fallback(
                "unsupported_schema_version",
                f"schema_version {version} is not supported.",
                f"Set schema_version to {SUPPORTED_SCHEMA_VERSION}.",
            )
        merged["schema_version"] = version

    for key in _BOOLEAN_KEYS:
        if key in data:
            value = data[key]
            if not isinstance(value, bool):
                return _fallback(
                    "invalid_boolean",
                    f"'{key}' must be a JSON boolean (true or false).",
                    f"Fix '{key}' to use true or false without quotes or numbers.",
                )
            merged[key] = value

    if "preferred_hand" in data:
        hand = data["preferred_hand"]
        if not isinstance(hand, str) or hand not in ALLOWED_PREFERRED_HANDS:
            allowed = ", ".join(ALLOWED_PREFERRED_HANDS)
            return _fallback(
                "invalid_preferred_hand",
                f"'preferred_hand' must be one of: {allowed}.",
                "Update 'preferred_hand' to a supported value.",
            )
        merged["preferred_hand"] = hand

    for key, required_value in _SAFETY_POLICIES.items():
        if merged[key] is not required_value:
            expected_text = "true" if required_value else "false"
            return _fallback(
                "safety_policy_violation",
                f"Phase 1 requires '{key}' to be {expected_text}.",
                f"Set '{key}' to {expected_text} in your config file.",
            )

    return AerisSettings(**merged), None


def load_settings(path: str | Path | None = None) -> tuple[AerisSettings, str | None]:
    """Load and validate settings from an explicit UTF-8 JSON path.

    When ``path`` is None, returns ``(DEFAULT_SETTINGS, None)`` without
    reading or creating any files. When an explicit path fails validation or
    cannot be read, preserves the file untouched and returns
    ``(DEFAULT_SETTINGS, warning)``.
    """
    if path is None:
        return DEFAULT_SETTINGS, None

    config_path = Path(path)
    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return _fallback(
            "missing_file",
            f"Configuration file not found: {config_path.name}.",
            "Check the --config path or omit --config to use defaults.",
        )
    except IsADirectoryError:
        return _fallback(
            "not_a_file",
            f"Configuration path is a directory: {config_path.name}.",
            "Pass a path to a JSON file.",
        )
    except UnicodeDecodeError:
        return _fallback(
            "invalid_utf8",
            f"Configuration file is not valid UTF-8: {config_path.name}.",
            "Save the configuration file using UTF-8 encoding.",
        )
    except OSError as exc:
        return _fallback(
            "unreadable_file",
            f"Could not read configuration file ({type(exc).__name__}).",
            "Check file permissions and try again.",
        )

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return _fallback(
            "malformed_json",
            f"Invalid JSON syntax at line {exc.lineno}, column {exc.colno}.",
            "Fix the JSON syntax in the configuration file.",
        )

    return _validate_and_build(parsed)

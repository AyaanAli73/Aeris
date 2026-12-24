"""Phase 1 automated tests for safe paused startup and config validation.

All tests are local, deterministic, and side-effect free: they use only
temporary paths, mocked read boundaries, and subprocesses with explicit
timeouts. They do not access cameras, microphones, networks, real user
configuration, or desktop input hooks.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from aeris.config import DEFAULT_SETTINGS, SUPPORTED_KEYS, AerisSettings, load_settings
from aeris.control.session import SessionState, create_session
from aeris.startup import build_startup_report, main

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_IMPORT_PREFIXES = (
    "cv2",
    "mediapipe",
    "PySide6",
    "pyautogui",
    "pynput",
    "sounddevice",
    "google.generativeai",
    "google.genai",
)


def _assert_safe_defaults(settings: AerisSettings) -> None:
    assert settings == DEFAULT_SETTINGS
    assert settings.schema_version == 1
    assert settings.practice_mode is True
    assert settings.camera_enabled is False
    assert settings.microphone_enabled is False
    assert settings.cloud_enabled is False
    assert settings.desktop_output_enabled is False
    assert settings.mirror_preview is True
    assert settings.preferred_hand == "auto"


# ---------------------------------------------------------------------------
# Mandatory test 1
# ---------------------------------------------------------------------------


def test_initial_state_is_paused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Default startup starts paused with safe flags and no side effects."""
    monkeypatch.chdir(tmp_path)

    report = build_startup_report()
    assert report.warning is None
    assert report.fallback_used is False
    assert report.config_path is None
    assert report.session.state is SessionState.PAUSED
    _assert_safe_defaults(report.settings)
    assert report.session.selected_hand is None
    assert report.session.held_inputs == ()

    # Creating a second session must not share mutable state.
    second_session = create_session(report.settings)
    assert second_session is not report.session
    assert second_session.state is SessionState.PAUSED
    assert second_session.selected_hand is None
    assert second_session.held_inputs == ()

    # CLI default startup writes no files in cwd and emits no stderr warning.
    exit_code = main([])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert "State: Paused" in captured.out
    assert "Practice mode: ON" in captured.out
    assert "Camera: OFF" in captured.out
    assert "Microphone: OFF" in captured.out
    assert "Cloud: OFF" in captured.out
    assert "Desktop output: OFF" in captured.out
    assert "Hand: None selected" in captured.out
    assert "Fallback" not in captured.out
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# Mandatory test 2
# ---------------------------------------------------------------------------


def test_invalid_config_restores_safe_defaults(tmp_path: Path) -> None:
    """Malformed JSON warns on stderr, recovers safely, and never alters the file."""
    bad_file = tmp_path / "broken.json"
    original_bytes = b'{"schema_version": 1, "practice_mode": true,'
    bad_file.write_bytes(original_bytes)

    report = build_startup_report(bad_file)
    assert report.fallback_used is True
    assert report.warning is not None
    assert "safe defaults" in report.warning.lower()
    assert report.session.state is SessionState.PAUSED
    _assert_safe_defaults(report.settings)
    assert bad_file.read_bytes() == original_bytes

    proc = subprocess.run(
        [sys.executable, "-m", "aeris", "--config", str(bad_file)],
        cwd=PROJECT_ROOT,
        shell=False,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    assert "safe defaults" in proc.stderr.lower()
    assert "Traceback" not in proc.stderr
    assert "Traceback" not in proc.stdout
    assert "State: Paused" in proc.stdout
    assert "Configuration: Fallback to safe defaults" in proc.stdout
    assert bad_file.read_bytes() == original_bytes


# ---------------------------------------------------------------------------
# Regression cases 1-8
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        ["not", "an", "object"],
        "false",
        {"practice_mode": "false"},
        {"camera_enabled": 0},
        {"microphone_enabled": 1},
        {"schema_version": 2},
        {"schema_version": 0},
        {"schema_version": True},
        {"preferred_hand": "both"},
        {"preferred_hand": 1},
        {"unknown_key": "value"},
        {"state": "Active"},
        {"active_state": True},
    ],
)
def test_invalid_types_and_shapes_fall_back(tmp_path: Path, payload: object) -> None:
    cfg = tmp_path / "invalid_shape.json"
    cfg.write_text(json.dumps(payload), encoding="utf-8")
    before = cfg.read_bytes()

    settings, warning = load_settings(cfg)
    assert warning is not None
    assert "safe defaults" in warning.lower()
    _assert_safe_defaults(settings)
    assert cfg.read_bytes() == before


@pytest.mark.parametrize(
    ("forbidden_key", "forbidden_value"),
    [
        ("practice_mode", False),
        ("camera_enabled", True),
        ("microphone_enabled", True),
        ("cloud_enabled", True),
        ("desktop_output_enabled", True),
    ],
)
def test_forbidden_safety_flags_reject_entire_document(
    tmp_path: Path,
    forbidden_key: str,
    forbidden_value: bool,
) -> None:
    """Valid preferences must NOT be partially applied when a safety flag fails."""
    cfg = tmp_path / f"forbidden_{forbidden_key}.json"
    cfg.write_text(
        json.dumps(
            {
                "preferred_hand": "left",
                "mirror_preview": False,
                forbidden_key: forbidden_value,
            }
        ),
        encoding="utf-8",
    )

    settings, warning = load_settings(cfg)
    assert warning is not None
    assert "safety_policy_violation" in warning
    _assert_safe_defaults(settings)


def test_valid_partial_config_merges_with_safe_defaults(tmp_path: Path) -> None:
    cfg = tmp_path / "partial.json"
    cfg.write_text(
        json.dumps({"mirror_preview": False, "preferred_hand": "left"}),
        encoding="utf-8",
    )

    settings, warning = load_settings(cfg)
    assert warning is None
    assert settings.mirror_preview is False
    assert settings.preferred_hand == "left"
    assert settings.schema_version == 1
    assert settings.practice_mode is True
    assert settings.camera_enabled is False
    assert settings.microphone_enabled is False
    assert settings.cloud_enabled is False
    assert settings.desktop_output_enabled is False


def test_paths_with_spaces_missing_invalid_utf8_and_permission_error(tmp_path: Path) -> None:
    spaced_dir = tmp_path / "folder with spaces"
    spaced_dir.mkdir()

    # Valid file in path with spaces
    valid_cfg = spaced_dir / "my config.json"
    valid_cfg.write_text(json.dumps({"preferred_hand": "right"}), encoding="utf-8")
    settings, warning = load_settings(valid_cfg)
    assert warning is None
    assert settings.preferred_hand == "right"

    # Missing file
    missing_cfg = spaced_dir / "does not exist.json"
    settings, warning = load_settings(missing_cfg)
    assert warning is not None
    assert "missing_file" in warning
    _assert_safe_defaults(settings)

    # Invalid UTF-8 bytes
    bad_utf8 = spaced_dir / "bad utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x00")
    settings, warning = load_settings(bad_utf8)
    assert warning is not None
    assert "invalid_utf8" in warning
    _assert_safe_defaults(settings)

    # Simulated PermissionError on narrow read boundary
    with mock.patch.object(Path, "read_text", side_effect=PermissionError("denied")):
        settings, warning = load_settings(valid_cfg)
    assert warning is not None
    assert "unreadable_file" in warning
    _assert_safe_defaults(settings)


def test_config_example_matches_defaults() -> None:
    example_path = PROJECT_ROOT / "config.example.json"
    raw = json.loads(example_path.read_text(encoding="utf-8"))
    assert set(raw.keys()) == SUPPORTED_KEYS

    settings, warning = load_settings(example_path)
    assert warning is None
    _assert_safe_defaults(settings)


def test_cli_subprocess_exit_codes() -> None:
    # Default run
    default_proc = subprocess.run(
        [sys.executable, "-m", "aeris"],
        cwd=PROJECT_ROOT,
        shell=False,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert default_proc.returncode == 0
    assert default_proc.stderr == ""
    assert "State: Paused" in default_proc.stdout
    assert "Configuration: Fallback" not in default_proc.stdout

    # Bad CLI option
    bad_cli = subprocess.run(
        [sys.executable, "-m", "aeris", "--does-not-exist"],
        cwd=PROJECT_ROOT,
        shell=False,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert bad_cli.returncode != 0
    assert "usage:" in bad_cli.stderr.lower()


def test_import_is_quiet_and_avoids_heavy_modules() -> None:
    check_code = (
        "import sys; "
        "import aeris, aeris.config, aeris.control.session, aeris.startup; "
        "aeris.startup.build_startup_report(); "
        f"forbidden = {FORBIDDEN_IMPORT_PREFIXES!r}; "
        "loaded = [m for m in sys.modules if m == 'cv2' or any(m == p or m.startswith(p + '.') for p in forbidden)]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        cwd=PROJECT_ROOT,
        shell=False,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"
    assert proc.stdout == ""
    assert proc.stderr == ""


def test_sentinel_secret_not_echoed_on_invalid_config(tmp_path: Path) -> None:
    sentinel = "AERIS_SENTINEL_DO_NOT_ECHO_987654"
    cfg = tmp_path / "secret_like.json"
    cfg.write_text(
        json.dumps({"unknown_secret": sentinel, "api_token": sentinel}),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, "-m", "aeris", "--config", str(cfg)],
        cwd=PROJECT_ROOT,
        shell=False,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    assert sentinel not in proc.stdout
    assert sentinel not in proc.stderr
    assert "safe defaults" in proc.stderr.lower()

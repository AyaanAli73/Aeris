"""Tests for AERIS Phase 3 Part 3.1: local Hand Landmarker model loader."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from aeris.vision.model_loader import (
    EXPECTED_MODEL_SHA256,
    EXPECTED_MODEL_SIZE_BYTES,
    MODEL_FILENAME,
    ModelStatus,
    close_detector,
    load_hand_landmarker,
    resolve_model_path,
)


def test_resolve_model_path_independent_of_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    resolved = resolve_model_path()
    assert resolved.name == MODEL_FILENAME
    assert resolved.parts[-3:] == ("assets", "models", MODEL_FILENAME)
    assert resolved.exists()


def test_resolve_model_path_frozen_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    resolved = resolve_model_path()
    expected = (tmp_path / "aeris" / "assets" / "models" / MODEL_FILENAME).resolve()
    assert resolved == expected


def test_missing_model_returns_setup_guidance_without_calling_factory(tmp_path: Path) -> None:
    called = False

    def _stub(path: Path, num_hands: int) -> object:
        nonlocal called
        del path, num_hands
        called = True
        return object()

    missing = tmp_path / "does_not_exist.task"
    result, detector = load_hand_landmarker(model_path=missing, factory=_stub)
    assert called is False
    assert detector is None
    assert result.status is ModelStatus.MISSING
    assert "setup" in result.message.lower()
    assert "retry" in result.message.lower()
    assert "paused" in result.message.lower()


def test_corrupt_and_empty_model_rejected_before_factory(tmp_path: Path) -> None:
    called = False

    def _stub(path: Path, num_hands: int) -> object:
        nonlocal called
        del path, num_hands
        called = True
        return object()

    empty_file = tmp_path / "empty.task"
    empty_file.write_bytes(b"")
    res_empty, det_empty = load_hand_landmarker(model_path=empty_file, factory=_stub)
    assert called is False
    assert det_empty is None
    assert res_empty.status is ModelStatus.CORRUPT
    assert "setup" in res_empty.message.lower()

    bad_file = tmp_path / "corrupt.task"
    bad_file.write_bytes(b"not a real mediapipe model bundle")
    res_bad, det_bad = load_hand_landmarker(model_path=bad_file, factory=_stub)
    assert called is False
    assert det_bad is None
    assert res_bad.status is ModelStatus.CORRUPT
    assert "checksum" in res_bad.message.lower()


def test_factory_failure_returns_load_failed() -> None:
    def _failing_factory(path: Path, num_hands: int) -> object:
        del path, num_hands
        raise RuntimeError("backend initialization failed")

    result, detector = load_hand_landmarker(factory=_failing_factory)
    assert detector is None
    assert result.status is ModelStatus.LOAD_FAILED
    assert "retry" in result.message.lower()
    assert "paused" in result.message.lower()


def test_real_hand_landmarker_loads_and_closes_offline() -> None:
    result, detector = load_hand_landmarker(num_hands=2)
    try:
        assert result.status is ModelStatus.OK
        assert result.size_bytes == EXPECTED_MODEL_SIZE_BYTES
        assert result.sha256 == EXPECTED_MODEL_SHA256
        assert detector is not None
    finally:
        close_detector(detector)

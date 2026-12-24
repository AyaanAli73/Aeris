"""Local MediaPipe Tasks Hand Landmarker loader with integrity checks.

Design rules for Phase 3 Part 3.1:
- Importing this module does NOT import mediapipe or open any model/device.
- Never downloads assets silently at startup; missing or corrupt files return
  typed guidance directing the user to Setup / Retry.
- Resolves model paths relative to the package assets directory (and supports
  future frozen builds via sys._MEIPASS).
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

MODEL_FILENAME = "hand_landmarker.task"
MODEL_SOURCE_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_LICENSE = "Apache License 2.0 (Google AI Edge / MediaPipe)"
EXPECTED_MODEL_SHA256 = "FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1"
EXPECTED_MODEL_SIZE_BYTES = 7819105


class ModelStatus(str, Enum):
    """Typed status for local hand model validation and loading."""

    OK = "ok"
    MISSING = "missing"
    CORRUPT = "corrupt"
    LOAD_FAILED = "load_failed"


@dataclass(frozen=True)
class ModelLoadResult:
    """Immutable outcome of validating or loading the local hand model."""

    status: ModelStatus
    model_path: Path
    message: str
    sha256: str = ""
    size_bytes: int = 0
    detail: str = ""


def resolve_model_path(
    filename: str = MODEL_FILENAME,
    base_dir: Path | None = None,
) -> Path:
    """Resolve a model asset path independent of the current working directory.

    Supports both normal package installs and future frozen bundles
    (PyInstaller-style ``sys.frozen`` + ``sys._MEIPASS``).
    """
    if base_dir is not None:
        return (Path(base_dir) / filename).resolve()

    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass is not None:
            return (Path(meipass) / "aeris" / "assets" / "models" / filename).resolve()

    package_root = Path(__file__).resolve().parents[1]
    return (package_root / "assets" / "models" / filename).resolve()


def compute_sha256(path: Path) -> str:
    """Return the uppercase SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def validate_model_file(
    model_path: Path,
    expected_sha256: str | None = EXPECTED_MODEL_SHA256,
) -> ModelLoadResult:
    """Validate that a local model file exists, is non-empty, and matches SHA-256."""
    resolved = Path(model_path).resolve()
    if not resolved.exists() or not resolved.is_file():
        return ModelLoadResult(
            status=ModelStatus.MISSING,
            model_path=resolved,
            message=(
                f"Hand model not found at '{resolved.name}'. Open Setup to place "
                f"{MODEL_FILENAME} in aeris/assets/models/ (see aeris/assets/models/README.md), "
                "then click Retry. Camera and control remain Paused."
            ),
        )

    size_bytes = resolved.stat().st_size
    if size_bytes <= 0:
        return ModelLoadResult(
            status=ModelStatus.CORRUPT,
            model_path=resolved,
            size_bytes=size_bytes,
            message=(
                f"Hand model file '{resolved.name}' is empty or corrupt. "
                "Re-run Setup to replace it and click Retry. Camera and control remain Paused."
            ),
        )

    actual_sha256 = compute_sha256(resolved)
    if expected_sha256 is not None and actual_sha256.upper() != expected_sha256.upper():
        return ModelLoadResult(
            status=ModelStatus.CORRUPT,
            model_path=resolved,
            sha256=actual_sha256,
            size_bytes=size_bytes,
            message=(
                f"Hand model checksum mismatch for '{resolved.name}'. "
                "Re-run Setup to restore the official asset and click Retry. "
                "Camera and control remain Paused."
            ),
            detail=f"expected={expected_sha256.upper()} actual={actual_sha256}",
        )

    return ModelLoadResult(
        status=ModelStatus.OK,
        model_path=resolved,
        sha256=actual_sha256,
        size_bytes=size_bytes,
        message=f"Hand model verified locally ({resolved.name}, {size_bytes} bytes).",
    )


def _default_landmarker_factory(model_path: Path, num_hands: int) -> object:
    """Create a local MediaPipe Tasks HandLandmarker (IMAGE mode, offline)."""
    from mediapipe.tasks import python as mp_tasks  # noqa: PLC0415
    from mediapipe.tasks.python import vision  # noqa: PLC0415

    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=num_hands,
    )
    return vision.HandLandmarker.create_from_options(options)


def load_hand_landmarker(
    model_path: Path | None = None,
    num_hands: int = 2,
    expected_sha256: str | None = EXPECTED_MODEL_SHA256,
    factory: Callable[[Path, int], object] | None = None,
) -> tuple[ModelLoadResult, object | None]:
    """Validate and construct a local HandLandmarker without network access."""
    resolved = resolve_model_path() if model_path is None else Path(model_path).resolve()
    validation = validate_model_file(resolved, expected_sha256=expected_sha256)
    if validation.status is not ModelStatus.OK:
        return validation, None

    builder = factory if factory is not None else _default_landmarker_factory
    try:
        detector = builder(resolved, num_hands)
    except Exception as exc:  # noqa: BLE001
        return (
            ModelLoadResult(
                status=ModelStatus.LOAD_FAILED,
                model_path=resolved,
                sha256=validation.sha256,
                size_bytes=validation.size_bytes,
                message=(
                    f"Could not load hand model '{resolved.name}' ({type(exc).__name__}). "
                    "Check Setup and click Retry. Camera and control remain Paused."
                ),
                detail=str(exc),
            ),
            None,
        )

    return validation, detector


def close_detector(detector: object | None) -> None:
    """Close a HandLandmarker instance cleanly if supported."""
    if detector is not None:
        close_fn = getattr(detector, "close", None)
        if callable(close_fn):
            close_fn()

"""Software verification tests for AERIS Phase 4 Part 4.1 printable markers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from scripts.make_markers import (
    A4_HEIGHT_MM,
    A4_WIDTH_MM,
    DEFAULT_DPI,
    REF_BAR_MM,
    decode_markers,
    export_markers,
    mm_to_px,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MARKERS_DIR = PROJECT_ROOT / "assets" / "markers"


def test_mm_to_px_dimensions_at_300_dpi() -> None:
    assert mm_to_px(30, DEFAULT_DPI) == 354
    assert mm_to_px(40, DEFAULT_DPI) == 472
    assert mm_to_px(REF_BAR_MM, DEFAULT_DPI) == 591
    assert mm_to_px(A4_WIDTH_MM, DEFAULT_DPI) == 2480
    assert mm_to_px(A4_HEIGHT_MM, DEFAULT_DPI) == 3508
    with pytest.raises(ValueError):
        mm_to_px(0, DEFAULT_DPI)


def test_exported_marker_cards_and_sheet_decode_exact_ids(tmp_path: Path) -> None:
    import cv2  # noqa: PLC0415

    paths = export_markers(output_dir=tmp_path, dpi=DEFAULT_DPI)
    assert len(paths) == 5

    expected = {
        "aruco_id07_30mm.png": [7],
        "aruco_id07_40mm.png": [7],
        "aruco_id23_30mm.png": [23],
        "aruco_id23_40mm.png": [23],
    }
    for name, exp_ids in expected.items():
        img = cv2.imread(str(tmp_path / name), cv2.IMREAD_GRAYSCALE)
        assert img is not None
        assert decode_markers(img) == exp_ids

    sheet = cv2.imread(str(tmp_path / "aeris_marker_sheet_a4.png"), cv2.IMREAD_GRAYSCALE)
    assert sheet is not None
    assert sheet.shape == (mm_to_px(A4_HEIGHT_MM, DEFAULT_DPI), mm_to_px(A4_WIDTH_MM, DEFAULT_DPI))
    counts = Counter(decode_markers(sheet))
    assert counts == Counter({7: 2, 23: 2})


def test_project_assets_markers_generated() -> None:
    sheet_path = MARKERS_DIR / "aeris_marker_sheet_a4.png"
    id07_40 = MARKERS_DIR / "aruco_id07_40mm.png"
    assert sheet_path.exists()
    assert id07_40.exists()

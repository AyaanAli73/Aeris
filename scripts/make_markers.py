"""Generate reproducible, actual-size (300 DPI) ArUco markers for AERIS Phase 4.

Uses OpenCV's DICT_4X4_50 dictionary to export:
- Individual cards: ID 07 and ID 23 at 30 mm and 40 mm black-square sizes,
  each with a quiet white margin and dashed/thin cut line.
- Combined A4 print sheet with a 50 mm reference scale bar for ruler checks.

Run from the project root:
    .\\.venv\\Scripts\\python.exe .\\scripts\\make_markers.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_DPI = 300
MM_PER_INCH = 25.4
MARKER_IDS: tuple[int, ...] = (7, 23)
MARKER_SIZES_MM: tuple[int, ...] = (30, 40)
QUIET_MARGIN_MM = 8.0
CUT_PAD_MM = 4.0
REF_BAR_MM = 50.0
A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0


def mm_to_px(mm: float, dpi: int = DEFAULT_DPI) -> int:
    """Convert millimetres to integer pixels at ``dpi``."""
    if mm <= 0 or dpi <= 0:
        raise ValueError("mm and dpi must be positive.")
    return int(round(mm * dpi / MM_PER_INCH))


def get_dictionary():
    import cv2  # noqa: PLC0415

    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def generate_marker_square(marker_id: int, side_px: int) -> np.ndarray:
    """Generate a single ArUco square image in grayscale uint8."""
    import cv2  # noqa: PLC0415

    dictionary = get_dictionary()
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dictionary, marker_id, side_px)
    return cv2.aruco.drawMarker(dictionary, marker_id, side_px)


def build_marker_card(
    marker_id: int,
    marker_mm: int,
    dpi: int = DEFAULT_DPI,
    margin_mm: float = QUIET_MARGIN_MM,
    cut_pad_mm: float = CUT_PAD_MM,
) -> np.ndarray:
    """Build a printable marker card with quiet white margin and cut border."""
    import cv2  # noqa: PLC0415

    marker_px = mm_to_px(marker_mm, dpi)
    margin_px = mm_to_px(margin_mm, dpi)
    pad_px = mm_to_px(cut_pad_mm, dpi)

    card_side = marker_px + 2 * (margin_px + pad_px)
    card = np.full((card_side, card_side), 255, dtype=np.uint8)

    marker = generate_marker_square(marker_id, marker_px)
    start = margin_px + pad_px
    card[start : start + marker_px, start : start + marker_px] = marker

    # Clear thin cut line around the quiet white margin.
    cv2.rectangle(
        card,
        (pad_px, pad_px),
        (card_side - pad_px - 1, card_side - pad_px - 1),
        color=120,
        thickness=2,
    )
    return card


def build_a4_sheet(dpi: int = DEFAULT_DPI) -> np.ndarray:
    """Build an A4 300 DPI sheet containing IDs 07 & 23 (30/40 mm) + 50 mm bar."""
    import cv2  # noqa: PLC0415

    sheet_w = mm_to_px(A4_WIDTH_MM, dpi)
    sheet_h = mm_to_px(A4_HEIGHT_MM, dpi)
    sheet = np.full((sheet_h, sheet_w), 255, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        sheet,
        "AERIS Marker Print Kit - DICT_4X4_50 (Print at 100% / Actual Size)",
        (mm_to_px(18, dpi), mm_to_px(22, dpi)),
        font,
        1.1,
        0,
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        sheet,
        "Use matte paper. Keep white margin intact. Keep spare copies out of camera view.",
        (mm_to_px(18, dpi), mm_to_px(32, dpi)),
        font,
        0.75,
        60,
        2,
        cv2.LINE_AA,
    )

    # 50 mm reference bar.
    bar_x0 = mm_to_px(18, dpi)
    bar_y0 = mm_to_px(48, dpi)
    bar_len = mm_to_px(REF_BAR_MM, dpi)
    cv2.line(sheet, (bar_x0, bar_y0), (bar_x0 + bar_len, bar_y0), 0, 5)
    cv2.line(sheet, (bar_x0, bar_y0 - 16), (bar_x0, bar_y0 + 16), 0, 4)
    cv2.line(sheet, (bar_x0 + bar_len, bar_y0 - 16), (bar_x0 + bar_len, bar_y0 + 16), 0, 4)
    cv2.putText(
        sheet,
        "50 mm reference line (verify with ruler before cutting)",
        (bar_x0, bar_y0 + mm_to_px(9, dpi)),
        font,
        0.7,
        0,
        2,
        cv2.LINE_AA,
    )

    # Place 40 mm row and 30 mm row.
    placements = [
        (7, 40, 20, 75, "ID 07 - 40 mm (Primary control hand)"),
        (23, 40, 115, 75, "ID 23 - 40 mm (Optional second hand)"),
        (7, 30, 20, 165, "ID 07 - 30 mm (Compact backup)"),
        (23, 30, 115, 165, "ID 23 - 30 mm (Compact backup)"),
    ]
    for marker_id, size_mm, x_mm, y_mm, caption in placements:
        card = build_marker_card(marker_id, size_mm, dpi=dpi)
        ch, cw = card.shape
        x0 = mm_to_px(x_mm, dpi)
        y0 = mm_to_px(y_mm, dpi)
        sheet[y0 : y0 + ch, x0 : x0 + cw] = card
        cv2.putText(
            sheet,
            caption,
            (x0, y0 - mm_to_px(4, dpi)),
            font,
            0.7,
            0,
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        sheet,
        "Note: Marker IDs identify a control track, not personal identity.",
        (mm_to_px(18, dpi), mm_to_px(275, dpi)),
        font,
        0.7,
        60,
        2,
        cv2.LINE_AA,
    )
    return sheet


def decode_markers(image: np.ndarray) -> list[int]:
    """Decode ArUco DICT_4X4_50 marker IDs present in ``image``."""
    import cv2  # noqa: PLC0415

    dictionary = get_dictionary()
    if hasattr(cv2.aruco, "ArucoDetector") and hasattr(cv2.aruco, "DetectorParameters"):
        detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        _corners, ids, _rejected = detector.detectMarkers(image)
    else:
        _corners, ids, _rejected = cv2.aruco.detectMarkers(image, dictionary)
    if ids is None:
        return []
    return sorted(int(x) for x in ids.flatten().tolist())


def export_markers(output_dir: Path | None = None, dpi: int = DEFAULT_DPI) -> list[Path]:
    """Export individual cards and the A4 print sheet into ``assets/markers``."""
    import cv2  # noqa: PLC0415

    target = (
        Path(__file__).resolve().parents[1] / "assets" / "markers"
        if output_dir is None
        else Path(output_dir)
    )
    target.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for marker_id in MARKER_IDS:
        for size_mm in MARKER_SIZES_MM:
            card = build_marker_card(marker_id, size_mm, dpi=dpi)
            out_path = target / f"aruco_id{marker_id:02d}_{size_mm}mm.png"
            if not cv2.imwrite(str(out_path), card):
                raise OSError(f"Failed to write marker image: {out_path}")
            written.append(out_path)

    sheet = build_a4_sheet(dpi=dpi)
    sheet_path = target / "aeris_marker_sheet_a4.png"
    if not cv2.imwrite(str(sheet_path), sheet):
        raise OSError(f"Failed to write marker sheet: {sheet_path}")
    written.append(sheet_path)
    return written


def main() -> int:
    import cv2  # noqa: PLC0415

    paths = export_markers()
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        ids = decode_markers(img) if img is not None else []
        print(f"Exported {path.name} ({img.shape[1]}x{img.shape[0]} px) -> decoded IDs: {ids}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

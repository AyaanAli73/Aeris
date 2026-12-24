"""ArUco DICT_4X4_50 wrist marker detector operating on unmirrored frames.

Design rules for Phase 4 Part 4.3:
- Lazy-imports cv2 so importing this module stays side-effect free.
- Always decodes the original, unmirrored analysis frame.
- Keeps only allowed IDs (default: 7 and 23) in ``markers`` while preserving
  duplicates as ambiguity signals and logging unexpected IDs diagnostically.
- Rejects non-finite, tiny, degenerate, and out-of-bounds candidates.
- Never activates controls or authenticates personal identity.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from aeris.capture.frame_clock import FramePacket
from aeris.vision.coordinates import AnalysisPixel, CoordinateTransform
from aeris.vision.types import (
    ALLOWED_MARKER_IDS,
    FrameMarkers,
    MarkerCorner,
    MarkerObservation,
)

MIN_MARKER_AREA_PX = 25.0
MIN_MARKER_SIDE_PX = 5.0


def compute_quad_metrics(
    corners: tuple[MarkerCorner, MarkerCorner, MarkerCorner, MarkerCorner],
) -> tuple[float, float, float, float, float]:
    """Return ``(center_x, center_y, area_px, perimeter_px, aspect_ratio)``."""
    cx = sum(c.x for c in corners) / 4.0
    cy = sum(c.y for c in corners) / 4.0

    # Shoelace area formula for ordered quadrilateral.
    area2 = 0.0
    sides: list[float] = []
    for i in range(4):
        c1 = corners[i]
        c2 = corners[(i + 1) % 4]
        area2 += c1.x * c2.y - c2.x * c1.y
        sides.append(math.hypot(c2.x - c1.x, c2.y - c1.y))

    area_px = abs(area2) * 0.5
    perimeter_px = sum(sides)
    max_side = max(sides) if sides else 0.0
    min_side = min(sides) if sides else 0.0
    aspect_ratio = (min_side / max_side) if max_side > 0.0 else 0.0
    return cx, cy, area_px, perimeter_px, aspect_ratio


def is_valid_marker_quad(
    corners: tuple[MarkerCorner, MarkerCorner, MarkerCorner, MarkerCorner],
    frame_width: int,
    frame_height: int,
    min_area_px: float = MIN_MARKER_AREA_PX,
    min_side_px: float = MIN_MARKER_SIDE_PX,
) -> bool:
    """Reject non-finite, out-of-bounds, tiny, or degenerate quadrilaterals."""
    if frame_width <= 0 or frame_height <= 0:
        return False
    for c in corners:
        if not (math.isfinite(c.x) and math.isfinite(c.y)):
            return False
        if c.x < 0.0 or c.x > float(frame_width) or c.y < 0.0 or c.y > float(frame_height):
            return False

    _cx, _cy, area_px, _perim, aspect = compute_quad_metrics(corners)
    if area_px < min_area_px or aspect <= 0.0:
        return False

    for i in range(4):
        c1 = corners[i]
        c2 = corners[(i + 1) % 4]
        if math.hypot(c2.x - c1.x, c2.y - c1.y) < min_side_px:
            return False
    return True


def marker_to_display_geometry(
    marker: MarkerObservation,
    transform: CoordinateTransform,
) -> tuple[list[tuple[float, float]], tuple[float, float]]:
    """Map marker corners and centre into display coords using ``transform``."""
    display_corners: list[tuple[float, float]] = []
    for corner in marker.corners:
        dp = transform.analysis_to_display(AnalysisPixel(corner.x, corner.y))
        display_corners.append((dp.x, dp.y))
    centre_dp = transform.analysis_to_display(AnalysisPixel(marker.center_x, marker.center_y))
    return display_corners, (centre_dp.x, centre_dp.y)


class MarkerDetector:
    """OpenCV ArUco DICT_4X4_50 detector for unmirrored analysis frames."""

    def __init__(
        self,
        allowed_ids: tuple[int, ...] = ALLOWED_MARKER_IDS,
        min_area_px: float = MIN_MARKER_AREA_PX,
        min_side_px: float = MIN_MARKER_SIDE_PX,
    ) -> None:
        self.allowed_ids = frozenset(allowed_ids)
        self.min_area_px = float(min_area_px)
        self.min_side_px = float(min_side_px)
        self._dictionary = None
        self._detector = None

    def _ensure_backend(self):
        import cv2  # noqa: PLC0415

        if self._dictionary is None:
            self._dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        if self._detector is None and hasattr(cv2.aruco, "ArucoDetector") and hasattr(
            cv2.aruco, "DetectorParameters"
        ):
            self._detector = cv2.aruco.ArucoDetector(
                self._dictionary, cv2.aruco.DetectorParameters()
            )
        return cv2, self._dictionary, self._detector

    def detect(
        self,
        image: np.ndarray,
        epoch: int = 0,
        sequence: int = 0,
        timestamp_s: float = 0.0,
    ) -> FrameMarkers:
        """Detect ArUco markers on an unmirrored BGR or grayscale frame."""
        if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim not in (2, 3):
            return FrameMarkers(
                epoch=epoch,
                sequence=sequence,
                timestamp_s=timestamp_s,
                width=0,
                height=0,
                markers=(),
            )

        height, width = int(image.shape[0]), int(image.shape[1])
        cv2, dictionary, detector = self._ensure_backend()

        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        if detector is not None:
            raw_corners, raw_ids, _rejected = detector.detectMarkers(gray)
        else:
            raw_corners, raw_ids, _rejected = cv2.aruco.detectMarkers(gray, dictionary)

        if raw_ids is None or len(raw_ids) == 0:
            return FrameMarkers(
                epoch=epoch,
                sequence=sequence,
                timestamp_s=timestamp_s,
                width=width,
                height=height,
                markers=(),
            )

        kept: list[MarkerObservation] = []
        unexpected: list[int] = []
        invalid_count = 0

        for corner_arr, id_val in zip(raw_corners, raw_ids.flatten().tolist()):
            marker_id = int(id_val)
            pts = corner_arr.reshape(4, 2)
            corners = tuple(MarkerCorner(x=float(pt[0]), y=float(pt[1])) for pt in pts)

            if not is_valid_marker_quad(
                corners,  # type: ignore[arg-type]
                width,
                height,
                min_area_px=self.min_area_px,
                min_side_px=self.min_side_px,
            ):
                invalid_count += 1
                continue

            if marker_id not in self.allowed_ids:
                unexpected.append(marker_id)
                continue

            cx, cy, area_px, perim_px, aspect = compute_quad_metrics(corners)  # type: ignore[arg-type]
            kept.append(
                MarkerObservation(
                    marker_id=marker_id,
                    corners=corners,  # type: ignore[arg-type]
                    center_x=cx,
                    center_y=cy,
                    area_px=area_px,
                    perimeter_px=perim_px,
                    aspect_ratio=aspect,
                )
            )

        counts = Counter(m.marker_id for m in kept)
        duplicates = tuple(sorted(mid for mid, cnt in counts.items() if cnt > 1))
        return FrameMarkers(
            epoch=epoch,
            sequence=sequence,
            timestamp_s=timestamp_s,
            width=width,
            height=height,
            markers=tuple(kept),
            unexpected_ids=tuple(sorted(unexpected)),
            duplicate_ids=duplicates,
            rejected_invalid_count=invalid_count,
        )

    def detect_frame(self, packet: FramePacket) -> FrameMarkers:
        """Detect markers directly from a captured FramePacket."""
        return self.detect(
            packet.bgr,  # type: ignore[arg-type]
            epoch=packet.epoch,
            sequence=packet.sequence,
            timestamp_s=packet.timestamp_s,
        )

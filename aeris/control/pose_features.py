"""Deterministic scale-invariant static-pose feature extractor (Part 12.3).

Schema version: ``aeris_pose_v1`` (fixed length: ``80`` finite floats).
Order:
1. Wrist-relative coordinates for landmarks ``1..20`` divided by palm width
   ``||lm[5] - lm[17]||`` (``20 * 3 = 60`` features).
2. Ten interior finger bend angles in radians (2 per finger across all 5
   fingers), computed with zero-length guards and ``clip(cos, -1, 1)``.
3. Ten pairwise fingertip distances between ``(4, 8, 12, 16, 20)`` divided by
   palm width.

Note: Apply the same ``mirror_x`` setting identically in training & inference.
Zero Qt, OpenCV, or OS-input imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FEATURE_SCHEMA_VERSION = "aeris_pose_v1"
DEFAULT_MIN_PALM_WIDTH = 1e-4
DEFAULT_MIN_SEGMENT_LENGTH = 1e-6

WRIST_INDEX = 0
INDEX_MCP_INDEX = 5
PINKY_MCP_INDEX = 17

ANGLE_TRIPLETS: tuple[tuple[str, int, int, int], ...] = (
    ("thumb_mcp", 1, 2, 3),
    ("thumb_ip", 2, 3, 4),
    ("index_pip", 5, 6, 7),
    ("index_dip", 6, 7, 8),
    ("middle_pip", 9, 10, 11),
    ("middle_dip", 10, 11, 12),
    ("ring_pip", 13, 14, 15),
    ("ring_dip", 14, 15, 16),
    ("pinky_pip", 17, 18, 19),
    ("pinky_dip", 18, 19, 20),
)

TIP_PAIRS: tuple[tuple[int, int], ...] = (
    (4, 8),
    (4, 12),
    (4, 16),
    (4, 20),
    (8, 12),
    (8, 16),
    (8, 20),
    (12, 16),
    (12, 20),
    (16, 20),
)


def _build_feature_names() -> tuple[str, ...]:
    names: list[str] = []
    for idx in range(1, 21):
        names.extend((f"lm_{idx}_x", f"lm_{idx}_y", f"lm_{idx}_z"))
    for label, _a, _b, _c in ANGLE_TRIPLETS:
        names.append(f"angle_{label}")
    for a, b in TIP_PAIRS:
        names.append(f"dist_tip_{a}_{b}")
    return tuple(names)


FEATURE_NAMES: tuple[str, ...] = _build_feature_names()
FEATURE_DIM: int = len(FEATURE_NAMES)


@dataclass(frozen=True)
class PoseFeatureVector:
    """Immutable versioned static-pose feature vector guaranteed finite."""

    schema_version: str
    values: tuple[float, ...]
    palm_width: float
    mirror_x: bool

    @property
    def dim(self) -> int:
        return len(self.values)

    def to_numpy(self) -> np.ndarray:
        return np.asarray(self.values, dtype=np.float64)


def _coerce_landmarks(raw: object | None) -> np.ndarray | None:
    if raw is None:
        return None
    seq = getattr(raw, "landmarks", raw)
    if not isinstance(seq, (list, tuple)) or len(seq) != 21:
        return None
    rows: list[tuple[float, float, float]] = []
    for item in seq:
        if hasattr(item, "x") and hasattr(item, "y"):
            x = getattr(item, "x")
            y = getattr(item, "y")
            z = getattr(item, "z", 0.0)
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            x = item[0]
            y = item[1]
            z = item[2] if len(item) >= 3 else 0.0
        else:
            return None
        if any(
            v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in (x, y, z)
        ):
            return None
        rows.append((float(x), float(y), float(z)))
    return np.asarray(rows, dtype=np.float64)


def _safe_angle_rad(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float | None:
    """Angle ABC in radians, guarded against zero lengths and rounding overflow."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if not (math.isfinite(n1) and math.isfinite(n2)) or n1 < DEFAULT_MIN_SEGMENT_LENGTH or n2 < DEFAULT_MIN_SEGMENT_LENGTH:
        return None
    cos_val = float(np.dot(v1, v2)) / (n1 * n2)
    cos_val = max(-1.0, min(1.0, cos_val))
    return float(math.acos(cos_val))


def extract_pose_features(
    hand_or_landmarks: object | None,
    *,
    mirror_x: bool = False,
    min_palm_width: float = DEFAULT_MIN_PALM_WIDTH,
) -> tuple[PoseFeatureVector | None, str]:
    """Extract a fixed-length ``80``-dim scale-invariant feature vector."""
    pts = _coerce_landmarks(hand_or_landmarks)
    if pts is None:
        return None, "incomplete_or_non_finite_landmarks"

    if mirror_x:
        pts = pts.copy()
        pts[:, 0] = -pts[:, 0]

    wrist = pts[WRIST_INDEX]
    rel = pts - wrist
    palm_w = float(np.linalg.norm(rel[INDEX_MCP_INDEX] - rel[PINKY_MCP_INDEX]))
    if not math.isfinite(palm_w) or palm_w < float(min_palm_width):
        return None, "palm_width_too_small"

    norm = rel / palm_w
    features: list[float] = []

    # 1. Wrist-relative normalized coords for landmarks 1..20 (60 features).
    for idx in range(1, 21):
        features.extend((float(norm[idx, 0]), float(norm[idx, 1]), float(norm[idx, 2])))

    # 2. Interior finger angles (10 features).
    for _label, ia, ib, ic in ANGLE_TRIPLETS:
        ang = _safe_angle_rad(norm[ia], norm[ib], norm[ic])
        if ang is None:
            return None, "degenerate_bone_segment"
        features.append(ang)

    # 3. Pairwise fingertip distances divided by palm width (10 features).
    for ia, ib in TIP_PAIRS:
        dist = float(np.linalg.norm(norm[ia] - norm[ib]))
        features.append(dist)

    arr = np.asarray(features, dtype=np.float64)
    if arr.shape != (FEATURE_DIM,) or not bool(np.all(np.isfinite(arr))):
        return None, "non_finite_feature_output"

    return (
        PoseFeatureVector(
            schema_version=FEATURE_SCHEMA_VERSION,
            values=tuple(float(v) for v in arr),
            palm_width=palm_w,
            mirror_x=bool(mirror_x),
        ),
        "ok",
    )

"""Deterministic tests for AERIS Phase 12 Part 12.3: pose features."""

from __future__ import annotations

import math
import sys

import numpy as np

from aeris.control.pose_features import (
    FEATURE_DIM,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_pose_features,
)
from aeris.vision.types import HandObservation, LandmarkPoint


def _base_pose(*, scale: float = 1.0, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> HandObservation:
    raw = [
        (0.50, 0.80, 0.00),  # 0 wrist
        (0.42, 0.72, -0.01), (0.37, 0.62, -0.02), (0.33, 0.54, -0.02), (0.29, 0.46, -0.03),  # thumb
        (0.40, 0.52, 0.00), (0.39, 0.40, 0.00), (0.39, 0.30, 0.00), (0.39, 0.21, 0.00),  # index
        (0.47, 0.50, 0.00), (0.47, 0.37, 0.00), (0.47, 0.26, 0.00), (0.47, 0.17, 0.00),  # middle
        (0.54, 0.52, 0.00), (0.55, 0.40, 0.00), (0.55, 0.30, 0.00), (0.55, 0.22, 0.00),  # ring
        (0.61, 0.55, 0.00), (0.61, 0.47, 0.01), (0.60, 0.52, 0.02), (0.59, 0.58, 0.02),  # pinky curled
    ]
    pts = tuple(LandmarkPoint(x * scale + tx, y * scale + ty, z * scale + tz) for x, y, z in raw)
    return HandObservation(landmarks=pts)


def test_scale_translation_invariance_determinism_and_schema() -> None:
    had_cv2 = "cv2" in sys.modules
    assert FEATURE_DIM == len(FEATURE_NAMES) == 80

    f_base, r0 = extract_pose_features(_base_pose(scale=1.0, tx=0.0, ty=0.0))
    f_repeat, _ = extract_pose_features(_base_pose(scale=1.0, tx=0.0, ty=0.0))
    f_scaled, r1 = extract_pose_features(_base_pose(scale=0.45, tx=0.25, ty=-0.12, tz=0.05))
    f_far, r2 = extract_pose_features(_base_pose(scale=2.20, tx=-0.30, ty=0.40, tz=-0.10))

    assert r0 == r1 == r2 == "ok"
    assert f_base is not None and f_repeat is not None and f_scaled is not None and f_far is not None
    assert f_base.schema_version == FEATURE_SCHEMA_VERSION
    assert f_base.dim == f_scaled.dim == f_far.dim == FEATURE_DIM
    # Bit-for-bit deterministic for identical inputs.
    assert f_base.values == f_repeat.values
    # Scale & translation invariant across distances.
    assert np.allclose(f_base.to_numpy(), f_scaled.to_numpy(), atol=1e-6)
    assert np.allclose(f_base.to_numpy(), f_far.to_numpy(), atol=1e-6)
    assert np.all(np.isfinite(f_base.to_numpy()))
    assert ("cv2" in sys.modules) == had_cv2


def test_mirror_preference_and_invalid_geometry_rejected() -> None:
    f_norm, _ = extract_pose_features(_base_pose(), mirror_x=False)
    f_mir, _ = extract_pose_features(_base_pose(), mirror_x=True)
    assert f_norm is not None and f_mir is not None
    # Normalized angles & tip distances (last 20 features) stay identical under mirror.
    assert np.allclose(f_norm.to_numpy()[60:], f_mir.to_numpy()[60:], atol=1e-6)
    # X coordinates flip sign.
    assert f_norm.values[0] == -f_mir.values[0]

    # None / incomplete / NaN rejected.
    assert extract_pose_features(None)[0] is None
    assert extract_pose_features(_base_pose().landmarks[:10])[0] is None
    bad_nan = list(_base_pose().landmarks)
    bad_nan[8] = LandmarkPoint(math.nan, 0.2, 0.0)
    assert extract_pose_features(tuple(bad_nan))[0] is None

    # Zero palm width rejected.
    collapsed = tuple(LandmarkPoint(0.5, 0.5, 0.0) for _ in range(21))
    assert extract_pose_features(collapsed) == (None, "palm_width_too_small")

    # Zero-length bone segment rejected safely without NaN.
    pts_zero_seg = list(_base_pose().landmarks)
    pts_zero_seg[6] = pts_zero_seg[5]
    assert extract_pose_features(tuple(pts_zero_seg)) == (None, "degenerate_bone_segment")

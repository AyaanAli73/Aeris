"""Offscreen tests for AERIS Phase 3 Part 3.3: 21-point landmark overlay."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from aeris.ui.preview import (
    LOCKED_HAND_STYLE,
    PREVIEW_HAND_STYLES,
    PreviewWidget,
    map_analysis_to_display,
    render_hand_overlay,
)
from aeris.vision.landmarks import (
    HAND_CONNECTIONS,
    KEY_LANDMARK_LABELS,
    RETAINED_FINGERTIP_INDICES,
)
from aeris.vision.types import (
    LANDMARKS_PER_HAND,
    FrameLandmarks,
    HandObservation,
    LandmarkPoint,
)


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_hand(base_x: float, base_y: float) -> HandObservation:
    pts = tuple(
        LandmarkPoint(
            x=base_x + (i % 5) * 0.03,
            y=base_y + (i // 5) * 0.04,
            z=0.0,
        )
        for i in range(LANDMARKS_PER_HAND)
    )
    return HandObservation(landmarks=pts)


def _make_frame_obs(epoch: int, seq: int, hands: tuple[HandObservation, ...]) -> FrameLandmarks:
    return FrameLandmarks(
        epoch=epoch,
        sequence=seq,
        timestamp_s=1.0,
        timestamp_ms=1000,
        width=400,
        height=300,
        hands=hands,
    )


def test_hand_connection_graph_and_labels() -> None:
    assert set(KEY_LANDMARK_LABELS.keys()) == {0, 4, 8, 12}
    assert RETAINED_FINGERTIP_INDICES == (4, 8, 12, 16, 20)
    assert len(HAND_CONNECTIONS) == 23
    for a, b in HAND_CONNECTIONS:
        assert 0 <= a < LANDMARKS_PER_HAND
        assert 0 <= b < LANDMARKS_PER_HAND
    # Preview styles differ per hand and from locked style.
    assert PREVIEW_HAND_STYLES[0].line_color != PREVIEW_HAND_STYLES[1].line_color
    assert PREVIEW_HAND_STYLES[0].dashed is True
    assert LOCKED_HAND_STYLE.dashed is False


def test_two_hands_render_separately_with_aligned_labels(qt_app: QApplication) -> None:
    del qt_app
    source = np.full((300, 400, 3), 20, dtype=np.uint8)
    snapshot = source.copy()
    hand_a = _make_hand(0.20, 0.25)
    hand_b = _make_hand(0.65, 0.30)
    obs = _make_frame_obs(epoch=1, seq=5, hands=(hand_a, hand_b))

    widget = PreviewWidget(mirror=False, show_skeleton=True)
    widget.resize(400, 300)
    matched = widget.set_frame_with_landmarks(source, epoch=1, sequence=5, observations=obs)
    assert matched is True
    widget.show()
    widget.repaint()
    QApplication.processEvents()

    lb = widget.current_letterbox()
    labels = widget.last_rendered_labels()
    assert len(labels) == 2
    for idx, hand in enumerate((hand_a, hand_b)):
        assert set(labels[idx].keys()) == {0, 4, 8, 12}
        for lm_idx in (0, 4, 8, 12):
            exp_x, exp_y = map_analysis_to_display(
                hand.landmarks[lm_idx].x,
                hand.landmarks[lm_idx].y,
                lb,
                mirrored=False,
            )
            got_x, got_y = labels[idx][lm_idx]
            assert got_x == pytest.approx(exp_x)
            assert got_y == pytest.approx(exp_y)

    # Mirror toggle flips display coordinates without touching source frame.
    widget.set_mirror(True)
    widget.repaint()
    QApplication.processEvents()
    mir_labels = widget.last_rendered_labels()
    exp_mx, exp_my = map_analysis_to_display(
        hand_a.landmarks[8].x,
        hand_a.landmarks[8].y,
        lb,
        mirrored=True,
    )
    assert mir_labels[0][8][0] == pytest.approx(exp_mx)
    assert mir_labels[0][8][1] == pytest.approx(exp_my)

    # Toggle skeleton off clears rendered labels and leaves source intact.
    widget.set_show_skeleton(False)
    widget.repaint()
    QApplication.processEvents()
    assert widget.last_rendered_labels() == ()
    assert np.array_equal(source, snapshot)
    widget.close()


def test_mismatched_frame_id_does_not_draw_overlay(qt_app: QApplication) -> None:
    del qt_app
    source = np.zeros((300, 400, 3), dtype=np.uint8)
    obs = _make_frame_obs(epoch=1, seq=5, hands=(_make_hand(0.2, 0.2),))
    widget = PreviewWidget(mirror=False, show_skeleton=True)
    widget.resize(400, 300)
    matched = widget.set_frame_with_landmarks(source, epoch=1, sequence=6, observations=obs)
    assert matched is False
    widget.repaint()
    assert widget.last_rendered_labels() == ()
    widget.close()


def test_empty_hands_out_of_frame_clipping_and_nan_skipped(qt_app: QApplication) -> None:
    del qt_app
    from aeris.ui.preview import compute_letterbox_rect

    # Empty hands list
    source = np.zeros((300, 400, 3), dtype=np.uint8)
    empty_obs = _make_frame_obs(epoch=1, seq=1, hands=())
    widget = PreviewWidget(mirror=False, show_skeleton=True)
    widget.resize(400, 300)
    assert widget.set_frame_with_landmarks(source, epoch=1, sequence=1, observations=empty_obs) is True
    widget.repaint()
    assert widget.last_rendered_labels() == ()
    widget.close()

    # Out-of-frame + NaN point handling
    bad_pts = list(_make_hand(0.2, 0.2).landmarks)
    bad_pts[0] = LandmarkPoint(x=-0.5, y=1.4, z=0.0)  # out of frame -> clipped
    bad_pts[4] = LandmarkPoint(x=float("nan"), y=0.5, z=0.0)  # invalid -> skipped
    bad_hand = HandObservation(landmarks=tuple(bad_pts))

    img = QImage(400, 300, QImage.Format.Format_RGB888)
    painter = QPainter(img)
    lb = compute_letterbox_rect(400, 300, 400, 300)
    rendered = render_hand_overlay(
        painter=painter,
        observation=bad_hand,
        rect=lb,
        mirrored=False,
        style=PREVIEW_HAND_STYLES[0],
    )
    painter.end()

    # Original landmark object must remain completely unmutated.
    assert bad_hand.landmarks[0].x == -0.5
    assert bad_hand.landmarks[0].y == 1.4
    # Clipped into viewport bounds; NaN point 4 skipped.
    assert rendered[0] == pytest.approx((0.0, 300.0))
    assert 4 not in rendered
    assert 8 in rendered and 12 in rendered

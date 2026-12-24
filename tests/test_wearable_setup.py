"""Tests for AERIS Phase 4 Part 4.2: finger sleeve wearable setup panel."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from aeris.ui.wearable_setup import (
    SLEEVE_LANDMARK_MAP,
    SleeveCheckStatus,
    SleeveObservation,
    WearableSetupPanel,
)


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_landmark_labels_do_not_swap_on_mirror(qt_app: QApplication) -> None:
    del qt_app
    assert SLEEVE_LANDMARK_MAP["index"][0] == 8
    assert SLEEVE_LANDMARK_MAP["thumb"][0] == 4
    assert "green" in SLEEVE_LANDMARK_MAP["index"][1].lower()
    assert "blue" in SLEEVE_LANDMARK_MAP["thumb"][1].lower()

    panel = WearableSetupPanel(sleeves_enabled=True, mirrored=False)
    try:
        idx_before = panel.index_mapping_label.text()
        thumb_before = panel.thumb_mapping_label.text()
        panel.set_mirrored(True)
        assert panel.index_mapping_label.text() == idx_before
        assert panel.thumb_mapping_label.text() == thumb_before
        assert "8" in idx_before and "green" in idx_before.lower()
        assert "4" in thumb_before and "blue" in thumb_before.lower()
    finally:
        panel.close()


def test_no_detection_disables_practice_and_offers_resample(qt_app: QApplication) -> None:
    del qt_app
    panel = WearableSetupPanel(sleeves_enabled=True)
    panel.show()
    QApplication.processEvents()
    try:
        assert panel.status is SleeveCheckStatus.NO_DETECTION
        assert panel.practice_control_enabled is False
        assert "no wrist marker" in panel.status_label.text().lower()
        assert panel.resample_button.isVisible()

        emitted: list[bool] = []
        panel.resample_requested.connect(lambda: emitted.append(True))
        panel.resample_button.click()
        assert emitted == [True]
    finally:
        panel.close()


def test_colour_cannot_substitute_for_wrist_tag(qt_app: QApplication) -> None:
    del qt_app
    panel = WearableSetupPanel(sleeves_enabled=True)
    try:
        panel.apply_observation(
            SleeveObservation(
                wrist_tag_present=False,
                index_green_detected=True,
                thumb_blue_detected=True,
            )
        )
        assert panel.status is SleeveCheckStatus.PARTIAL
        assert "cannot substitute" in panel.status_label.text().lower()
        assert panel.practice_control_enabled is False
    finally:
        panel.close()


def test_partial_ready_and_opt_out_states(qt_app: QApplication) -> None:
    del qt_app
    panel = WearableSetupPanel(sleeves_enabled=True)
    panel.show()
    QApplication.processEvents()
    try:
        # Partial: green detected, blue missing.
        panel.apply_observation(
            SleeveObservation(
                wrist_tag_present=True,
                index_green_detected=True,
                thumb_blue_detected=False,
            )
        )
        assert panel.status is SleeveCheckStatus.PARTIAL
        assert "thumb blue" in panel.status_label.text().lower()
        assert panel.resample_button.isVisible()
        assert panel.practice_control_enabled is False

        # Ready: ID 07 + both sleeves.
        panel.apply_observation(
            SleeveObservation(
                wrist_tag_present=True,
                index_green_detected=True,
                thumb_blue_detected=True,
            )
        )
        assert panel.status is SleeveCheckStatus.READY
        assert not panel.resample_button.isVisible()
        assert panel.practice_control_enabled is False

        # User opts out of sleeve checks.
        panel.sleeves_checkbox.setChecked(False)
        QApplication.processEvents()
        assert panel.status is SleeveCheckStatus.DISABLED
        assert panel.practice_control_enabled is False
    finally:
        panel.close()

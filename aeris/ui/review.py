"""Ask-mode crop & question review panel (Phase 11 Part 11.3).

Shows ONLY the exact approved rectangular crop and editable question.
Excludes full desktop, webcam feed, and background audio. Cancel discards
the image and state immediately with zero network requests.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from aeris.services.screen_selection import CropPayload, CropReviewSession
from aeris.ui.theme import COLOR_BG_CAMERA, COLOR_BORDER, build_stylesheet


class CropReviewPanel(QFrame):
    """Explicit consent & review window before any optional Gemini send."""

    send_once_requested = Signal(object)  # CropPayload
    cancelled = Signal()

    def __init__(
        self,
        session: CropReviewSession | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.session = session if session is not None else CropReviewSession()
        self.setObjectName("PageCard")
        self.setAccessibleName("AERIS Ask Mode Crop Review")
        self.setStyleSheet(build_stylesheet())
        self._build_ui()
        self._refresh_controls()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("Ask Mode — Review Crop & Question Before Sending", self)
        title.setObjectName("PreviewTitle")
        header.addWidget(title)
        header.addStretch(1)
        badge = QLabel("Crop Only — No Desktop / Webcam / Audio", self)
        badge.setObjectName("CameraBadge")
        header.addWidget(badge)
        outer.addLayout(header)

        self.crop_preview_label = QLabel("No crop selected.", self)
        self.crop_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.crop_preview_label.setMinimumSize(320, 180)
        self.crop_preview_label.setStyleSheet(
            f"background-color: {COLOR_BG_CAMERA}; border: 1px solid {COLOR_BORDER}; border-radius: 8px;"
        )
        self.crop_preview_label.setAccessibleName("Selected image crop preview")
        outer.addWidget(self.crop_preview_label, 1)

        self.meta_label = QLabel("Bounds: — | DPI: —", self)
        self.meta_label.setObjectName("StatusKey")
        outer.addWidget(self.meta_label)

        self.question_edit = QPlainTextEdit(self)
        self.question_edit.setObjectName("KeyboardDraftEdit")
        self.question_edit.setAccessibleName("Review and edit question")
        self.question_edit.setPlaceholderText("Review or edit your question here…")
        self.question_edit.setMinimumHeight(72)
        self.question_edit.setMaximumHeight(110)
        self.question_edit.textChanged.connect(self._on_question_changed)
        outer.addWidget(self.question_edit)

        self.consent_checkbox = QCheckBox(
            "I approve sending ONLY this cropped image and question once.",
            self,
        )
        self.consent_checkbox.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.consent_checkbox.setAccessibleName("Approve sending this crop and question once")
        self.consent_checkbox.toggled.connect(self._on_consent_toggled)
        outer.addWidget(self.consent_checkbox)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.cancel_btn = QPushButton("Cancel", self)
        self.cancel_btn.setObjectName("StopButton")
        self.cancel_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.cancel_btn.setAccessibleName("Cancel and discard crop")
        self.cancel_btn.clicked.connect(self.cancel_review)
        btn_row.addWidget(self.cancel_btn)

        self.send_btn = QPushButton("Send once", self)
        self.send_btn.setObjectName("PrimaryButton")
        self.send_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.send_btn.setAccessibleName("Send approved crop and question once")
        self.send_btn.clicked.connect(self._on_send_once)
        btn_row.addWidget(self.send_btn)
        outer.addLayout(btn_row)

        self.status_label = QLabel("Nothing will be sent unless you approve and click Send once.", self)
        self.status_label.setObjectName("MutedNote")
        outer.addWidget(self.status_label)

    def load_payload(self, payload: CropPayload) -> None:
        self.session.payload = payload
        self.session.approved = False
        img = QImage.fromData(payload.crop_png_bytes, "PNG")
        pix = QPixmap.fromImage(img)
        self.crop_preview_label.setPixmap(
            pix.scaled(
                self.crop_preview_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        b = payload.selection.bounds
        self.meta_label.setText(
            f"Source: {payload.selection.source_id} ({payload.selection.monitor_id}) | "
            f"Bounds: ({b.left},{b.top}) {b.width}×{b.height} | DPI: {payload.selection.dpi_scale:g}"
        )
        self.question_edit.blockSignals(True)
        self.question_edit.setPlainText(payload.question)
        self.question_edit.blockSignals(False)
        self.consent_checkbox.blockSignals(True)
        self.consent_checkbox.setChecked(False)
        self.consent_checkbox.blockSignals(False)
        self._refresh_controls()

    def _on_question_changed(self) -> None:
        self.session.update_question(self.question_edit.toPlainText())
        if self.consent_checkbox.isChecked():
            self.consent_checkbox.blockSignals(True)
            self.consent_checkbox.setChecked(False)
            self.consent_checkbox.blockSignals(False)
        self.status_label.setText("Question edited — re-approve before sending.")
        self._refresh_controls()

    def _on_consent_toggled(self, checked: bool) -> None:
        if checked:
            ok = self.session.approve()
            if not ok:
                self.consent_checkbox.blockSignals(True)
                self.consent_checkbox.setChecked(False)
                self.consent_checkbox.blockSignals(False)
                self.status_label.setText("Select a crop and enter a question before approving.")
        else:
            self.session.approved = False
        self._refresh_controls()

    def _refresh_controls(self) -> None:
        ok, _ = self.session.can_send_once()
        self.send_btn.setEnabled(ok)

    def _on_send_once(self) -> None:
        ok, payload, reason = self.session.consume_send_once()
        if not ok or payload is None:
            self.status_label.setText(f"Blocked: {reason}")
            self._refresh_controls()
            return
        self._clear_ui()
        self.status_label.setText("Approved payload dispatched once.")
        self.send_once_requested.emit(payload)

    def cancel_review(self) -> None:
        self.session.cancel()
        self._clear_ui()
        self.status_label.setText("Cancelled — crop discarded, zero requests sent.")
        self.cancelled.emit()

    def _clear_ui(self) -> None:
        self.crop_preview_label.setPixmap(QPixmap())
        self.crop_preview_label.setText("No crop selected.")
        self.meta_label.setText("Bounds: — | DPI: —")
        self.question_edit.blockSignals(True)
        self.question_edit.clear()
        self.question_edit.blockSignals(False)
        self.consent_checkbox.blockSignals(True)
        self.consent_checkbox.setChecked(False)
        self.consent_checkbox.blockSignals(False)
        self._refresh_controls()

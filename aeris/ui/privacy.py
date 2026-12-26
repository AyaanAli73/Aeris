"""Independent privacy & redacted diagnostics control panel (Phase 14 Part 14.5).

Design rules:
- Separate OFF-by-default toggles for Camera, Microphone, Screen Crop, and
  Online Cloud (Gemini proxy).
- Turning Camera or Mic OFF releases the device immediately; turning Cloud OFF
  invalidates pending approvals mid-request.
- Diagnostic summary preview & export contain ONLY counts, timings, and safe
  reason codes (zero raw video, audio, drafts, transcripts, crops, or API keys).
- Zero ``cv2``, zero ``pyautogui``/``pynput``, zero bundled credentials.
"""

from __future__ import annotations

import json

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from aeris.services.diagnostics import DiagnosticLog, PrivacyPermissions
from aeris.ui.theme import COLOR_STATE_PAUSED, build_stylesheet


class PrivacyControlPanel(QFrame):
    """Manage independent device/cloud privacy toggles & redacted diagnostic export."""

    permissions_changed = Signal()

    def __init__(
        self,
        permissions: PrivacyPermissions | None = None,
        diagnostic_log: DiagnosticLog | None = None,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.permissions = permissions if permissions is not None else PrivacyPermissions()
        self.diagnostic_log = diagnostic_log if diagnostic_log is not None else DiagnosticLog()

        self.setObjectName("PageCard")
        self.setAccessibleName("AERIS Privacy and Diagnostics Controls")
        self.setStyleSheet(build_stylesheet())
        self._build_ui()
        self._sync_checkboxes()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        title = QLabel("Privacy Controls & Redacted Diagnostics (Offline by Default)", self)
        title.setObjectName("PreviewTitle")
        outer.addWidget(title)

        self.camera_cb = QCheckBox("Camera Preview — In-memory only (OFF releases webcam immediately)", self)
        self.mic_cb = QCheckBox("Microphone (Local Whisper) — No background listening or saved audio", self)
        self.crop_cb = QCheckBox("Screen Crop Review — Single user-selected crop only (no full desktop)", self)
        self.cloud_cb = QCheckBox("Online Cloud (Gemini Proxy) — OFF invalidates pending approvals", self)

        for cb, acc, slot in (
            (self.camera_cb, "Toggle camera preview permission", lambda v: self._toggle("camera", bool(v))),
            (self.mic_cb, "Toggle microphone permission", lambda v: self._toggle("mic", bool(v))),
            (self.crop_cb, "Toggle screen crop permission", lambda v: self._toggle("crop", bool(v))),
            (self.cloud_cb, "Toggle online cloud permission", lambda v: self._toggle("cloud", bool(v))),
        ):
            cb.setAccessibleName(acc)
            cb.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            cb.toggled.connect(slot)
            outer.addWidget(cb)

        explain = QLabel(
            "Default diagnostic logs record ONLY timings, counts, and short reason codes.\n"
            "Raw video, audio, typed drafts, transcripts, screen crops, API keys, and personal paths are excluded.",
            self,
        )
        explain.setObjectName("MutedNote")
        explain.setWordWrap(True)
        outer.addWidget(explain)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self.preview_btn = QPushButton("Preview Summary", self)
        self.preview_btn.setObjectName("SecondaryButton")
        self.preview_btn.setAccessibleName("Preview redacted diagnostic summary")
        self.preview_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.preview_btn.clicked.connect(self.refresh_summary_preview)
        btn_row.addWidget(self.preview_btn)

        self.export_btn = QPushButton("Export Redacted JSON…", self)
        self.export_btn.setObjectName("PrimaryButton")
        self.export_btn.setAccessibleName("Export redacted diagnostic JSON file")
        self.export_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.export_btn.clicked.connect(self._prompt_export)
        btn_row.addWidget(self.export_btn)

        self.delete_logs_btn = QPushButton("Delete Logs", self)
        self.delete_logs_btn.setObjectName("SecondaryButton")
        self.delete_logs_btn.setAccessibleName("Delete in-memory diagnostic logs")
        self.delete_logs_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.delete_logs_btn.clicked.connect(self.delete_logs)
        btn_row.addWidget(self.delete_logs_btn)

        btn_row.addStretch(1)

        self.disable_all_btn = QPushButton("Disable All & Reset", self)
        self.disable_all_btn.setObjectName("StopButton")
        self.disable_all_btn.setAccessibleName("Disable all privacy toggles and invalidate approvals")
        self.disable_all_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.disable_all_btn.clicked.connect(self.disable_all)
        btn_row.addWidget(self.disable_all_btn)
        outer.addLayout(btn_row)

        self.summary_preview = QPlainTextEdit(self)
        self.summary_preview.setReadOnly(True)
        self.summary_preview.setAccessibleName("Redacted diagnostic summary preview")
        self.summary_preview.setMinimumHeight(140)
        outer.addWidget(self.summary_preview, 1)

        self.status_label = QLabel("All privacy-sensitive features start OFF.", self)
        self.status_label.setObjectName("StatusKey")
        self.status_label.setStyleSheet(f"color: {COLOR_STATE_PAUSED}; font-weight: 600;")
        outer.addWidget(self.status_label)

    def _sync_checkboxes(self) -> None:
        for cb, val in (
            (self.camera_cb, self.permissions.camera_enabled),
            (self.mic_cb, self.permissions.microphone_enabled),
            (self.crop_cb, self.permissions.screen_crop_enabled),
            (self.cloud_cb, self.permissions.cloud_online_enabled),
        ):
            cb.blockSignals(True)
            cb.setChecked(val)
            cb.blockSignals(False)

    def _toggle(self, kind: str, enabled: bool) -> None:
        if kind == "camera":
            self.permissions.set_camera(enabled)
        elif kind == "mic":
            self.permissions.set_microphone(enabled)
        elif kind == "crop":
            self.permissions.set_screen_crop(enabled)
        elif kind == "cloud":
            self.permissions.set_cloud_online(enabled)
        self.status_label.setText(f"Updated {kind}: {'ON' if enabled else 'OFF (revoked/released)'}.")
        self.permissions_changed.emit()

    def refresh_summary_preview(self) -> str:
        text = json.dumps(self.diagnostic_log.build_redacted_summary(), indent=2, sort_keys=True)
        self.summary_preview.setPlainText(text)
        self.status_label.setText("Showing redacted non-content summary.")
        return text

    def _prompt_export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Redacted Diagnostics",
            "aeris_diagnostics.json",
            "JSON Files (*.json)",
        )
        if path:
            ok, reason = self.diagnostic_log.export_redacted_json(path)
            self.status_label.setText(f"Export {'complete' if ok else 'failed'}: {reason}.")

    def delete_logs(self) -> int:
        dropped = self.diagnostic_log.clear()
        self.summary_preview.clear()
        self.status_label.setText(f"Deleted {dropped} diagnostic event(s).")
        return dropped

    def disable_all(self) -> None:
        self.permissions.reset_all()
        self._sync_checkboxes()
        self.status_label.setText("All privacy toggles OFF; devices released & approvals invalidated.")
        self.permissions_changed.emit()

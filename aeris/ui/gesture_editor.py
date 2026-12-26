"""Custom static-pose gesture editor panel (Phase 12 Part 12.1).

Accessible via physical keyboard (``StrongFocus``, tab order, accessible names).
Never executes actions while editing/training. Protects reserved Pause, Stop,
and emergency-stop shortcuts, and warns clearly on duplicate bindings.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from aeris.control.custom_pose import CustomPoseMatch, TrainedPoseModel, match_pose_hand
from aeris.control.session import SessionMode
from aeris.services.gesture_bindings import (
    SUPPORTED_ACTIONS,
    GestureBindingRegistry,
    PersistenceOutcome,
    actions_for_mode,
    load_profile_bundle,
    save_profile_bundle,
)
from aeris.services.gesture_training import EvaluationReport
from aeris.services.sample_capture import SampleDatasetStore
from aeris.ui.theme import COLOR_STATE_PAUSED, build_stylesheet

_EDITOR_MODES: tuple[tuple[SessionMode, str], ...] = (
    (SessionMode.SLIDES, "Slides"),
    (SessionMode.DRAW, "Draw"),
    (SessionMode.KEYBOARD, "Keyboard"),
    (SessionMode.PRACTICE, "Practice"),
)


class GestureEditorPanel(QFrame):
    """Manage custom static-pose gesture bindings safely (training blocks execution)."""

    bindings_changed = Signal()

    def __init__(
        self,
        registry: GestureBindingRegistry | None = None,
        *,
        confirm_replace_fn: Callable[[str], bool] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.registry = registry if registry is not None else GestureBindingRegistry()
        self.registry.training_mode = True
        self.sample_store = SampleDatasetStore()
        self._confirm_replace_fn = confirm_replace_fn
        self._current_model: TrainedPoseModel | None = None
        self._last_eval_report: EvaluationReport | None = None
        self._confusing_poses: tuple[str, ...] = ()
        self.last_dispatched_action: str | None = None  # always None in preview/training

        self.setObjectName("PageCard")
        self.setAccessibleName("AERIS Custom Gesture Editor")
        self.setStyleSheet(build_stylesheet())
        self._build_ui()
        self._populate_actions()
        self._refresh_list()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("Custom Gesture Editor (Static Poses — Training Mode)", self)
        title.setObjectName("PreviewTitle")
        header.addWidget(title)
        header.addStretch(1)
        badge = QLabel("Actions Blocked During Edit/Train", self)
        badge.setObjectName("CameraBadge")
        header.addWidget(badge)
        outer.addLayout(header)

        # Form row: name, mode, allowlisted action.
        form = QHBoxLayout()
        form.setSpacing(8)

        self.name_edit = QLineEdit(self)
        self.name_edit.setPlaceholderText("Gesture name (e.g., Three-Finger Canvas)")
        self.name_edit.setAccessibleName("Custom gesture name")
        self.name_edit.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        form.addWidget(self.name_edit, 2)

        self.mode_combo = QComboBox(self)
        self.mode_combo.setObjectName("CameraCombo")
        self.mode_combo.setAccessibleName("Target mode for custom gesture")
        self.mode_combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        for mode, label in _EDITOR_MODES:
            self.mode_combo.addItem(label, mode)
        self.mode_combo.currentIndexChanged.connect(self._populate_actions)
        form.addWidget(self.mode_combo, 1)

        self.action_combo = QComboBox(self)
        self.action_combo.setObjectName("CameraCombo")
        self.action_combo.setAccessibleName("Allowlisted local action")
        self.action_combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        form.addWidget(self.action_combo, 2)
        outer.addLayout(form)

        # Action buttons.
        btns = QHBoxLayout()
        btns.setSpacing(8)

        self.add_btn = QPushButton("Add Gesture", self)
        self.add_btn.setObjectName("PrimaryButton")
        self.add_btn.setAccessibleName("Add custom gesture binding")
        self.add_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.add_btn.clicked.connect(self.add_current_binding)
        btns.addWidget(self.add_btn)

        self.cancel_btn = QPushButton("Cancel", self)
        self.cancel_btn.setObjectName("SecondaryButton")
        self.cancel_btn.setAccessibleName("Cancel and clear gesture form")
        self.cancel_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.cancel_btn.clicked.connect(self.cancel_form)
        btns.addWidget(self.cancel_btn)

        btns.addStretch(1)

        self.toggle_btn = QPushButton("Enable / Disable", self)
        self.toggle_btn.setObjectName("SecondaryButton")
        self.toggle_btn.setAccessibleName("Toggle selected binding enabled status")
        self.toggle_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.toggle_btn.clicked.connect(self.toggle_selected_binding)
        btns.addWidget(self.toggle_btn)

        self.disable_btn = QPushButton("Disable", self)
        self.disable_btn.setObjectName("SecondaryButton")
        self.disable_btn.setAccessibleName("Disable selected custom gesture binding")
        self.disable_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.disable_btn.clicked.connect(self.disable_selected_binding)
        btns.addWidget(self.disable_btn)

        self.delete_btn = QPushButton("Delete", self)
        self.delete_btn.setObjectName("StopButton")
        self.delete_btn.setAccessibleName("Delete selected custom gesture binding")
        self.delete_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.delete_btn.clicked.connect(self.delete_selected_binding)
        btns.addWidget(self.delete_btn)
        outer.addLayout(btns)

        # Preview & held-out verification row (Part 12.5).
        preview_row = QHBoxLayout()
        preview_row.setSpacing(8)

        self.accept_btn = QPushButton("Accept", self)
        self.accept_btn.setObjectName("PrimaryButton")
        self.accept_btn.setAccessibleName("Accept validated custom gesture binding")
        self.accept_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.accept_btn.clicked.connect(self.accept_selected_binding)
        preview_row.addWidget(self.accept_btn)

        self.retry_btn = QPushButton("Retry", self)
        self.retry_btn.setObjectName("SecondaryButton")
        self.retry_btn.setAccessibleName("Retry custom gesture verification")
        self.retry_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.retry_btn.clicked.connect(self.retry_selected_binding)
        preview_row.addWidget(self.retry_btn)

        self.revert_btn = QPushButton("Revert Defaults", self)
        self.revert_btn.setObjectName("SecondaryButton")
        self.revert_btn.setAccessibleName("Revert custom gestures to defaults")
        self.revert_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.revert_btn.clicked.connect(self.revert_to_defaults)
        preview_row.addWidget(self.revert_btn)
        preview_row.addStretch(1)
        outer.addLayout(preview_row)

        self.preview_label = QLabel("Preview (practice only — no action dispatched): none", self)
        self.preview_label.setObjectName("StatusKey")
        self.preview_label.setAccessibleName("Custom gesture practice preview prediction")
        self.preview_label.setWordWrap(True)
        outer.addWidget(self.preview_label)

        self.eval_summary_label = QLabel("Held-out verification: not run yet.", self)
        self.eval_summary_label.setObjectName("MutedNote")
        self.eval_summary_label.setAccessibleName("Held-out verification confusion summary")
        self.eval_summary_label.setWordWrap(True)
        outer.addWidget(self.eval_summary_label)

        self.warning_label = QLabel("Reserved safety commands (Pause, Stop, Ctrl+Alt+F10) cannot be reassigned.", self)
        self.warning_label.setObjectName("StatusKey")
        self.warning_label.setStyleSheet(f"color: {COLOR_STATE_PAUSED}; font-weight: 600;")
        self.warning_label.setWordWrap(True)
        self.warning_label.setAccessibleName("Gesture editor status and warning message")
        outer.addWidget(self.warning_label)

        self.binding_list = QListWidget(self)
        self.binding_list.setAccessibleName("Custom gesture bindings list")
        self.binding_list.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        outer.addWidget(self.binding_list, 1)

        self.session_hint_label = QLabel(
            "Tip: Vary pose angle & distance across 2 separate recording sessions, "
            "and include 'rest' / similar negative poses before validating (no photos stored).",
            self,
        )
        self.session_hint_label.setObjectName("MutedNote")
        self.session_hint_label.setWordWrap(True)
        outer.addWidget(self.session_hint_label)

        self.session_summary_label = QLabel("Recorded sessions: 0 (numerical landmarks only)", self)
        self.session_summary_label.setObjectName("StatusKey")
        outer.addWidget(self.session_summary_label)

    def _current_mode(self) -> SessionMode | None:
        raw = self.mode_combo.currentData()
        if isinstance(raw, SessionMode):
            return raw
        if isinstance(raw, str):
            try:
                return SessionMode(raw)
            except ValueError:
                return None
        return None

    def refresh_sessions(self, profile_id: str | None = None) -> None:
        sessions = self.sample_store.list_sessions(profile_id=profile_id)
        neg_note = ""
        if profile_id and sessions and not self.sample_store.has_negatives(profile_id):
            neg_note = " — add 'rest' / negative poses!"
        self.session_summary_label.setText(
            f"Recorded sessions: {len(sessions)} (numerical landmarks only){neg_note}"
        )

    def _populate_actions(self) -> None:
        self.action_combo.clear()
        mode = self._current_mode()
        if mode is None:
            return
        for act in actions_for_mode(mode):
            self.action_combo.addItem(act.label, act.action_id)

    def _refresh_list(self) -> None:
        selected_id = self._selected_binding_id()
        self.binding_list.clear()
        restore_row = -1
        for row, b in enumerate(self.registry.list_bindings()):
            act = SUPPORTED_ACTIONS.get(b.action_id)
            act_label = act.label if act is not None else b.action_id
            status = "Enabled" if b.enabled else ("Disabled — Validated" if b.validated else "Disabled — Pending Review")
            item = QListWidgetItem(f"{b.name}  |  {b.mode.value}  →  {act_label}  [{status}]")
            item.setData(Qt.ItemDataRole.UserRole, b.binding_id)
            self.binding_list.addItem(item)
            if selected_id and b.binding_id == selected_id:
                restore_row = row
        if restore_row >= 0:
            self.binding_list.setCurrentRow(restore_row)

    def _selected_binding_id(self) -> str | None:
        item = self.binding_list.currentItem()
        if item is None:
            return None
        val = item.data(Qt.ItemDataRole.UserRole)
        return str(val) if val else None

    def _default_confirm_replace(self, warning: str) -> bool:
        choice = QMessageBox.question(
            self,
            "Replace Existing Binding?",
            warning,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return choice == QMessageBox.StandardButton.Yes

    def add_current_binding(self):
        name = self.name_edit.text()
        mode = self._current_mode()
        action_id = str(self.action_combo.currentData() or "")
        if mode is None:
            self.warning_label.setText("Choose a valid mode first.")
            return None

        res = self.registry.add_binding(name, mode, action_id, confirm_replace=False)
        if not res.ok and res.reason == "duplicate_binding":
            self.warning_label.setText(res.warning)
            confirm = self._confirm_replace_fn or self._default_confirm_replace
            if confirm(res.warning):
                res = self.registry.add_binding(name, mode, action_id, confirm_replace=True)
            else:
                return res

        if not res.ok:
            self.warning_label.setText(res.warning or res.reason)
            return res

        self.name_edit.clear()
        self.warning_label.setText(f"Added '{res.binding.name}' (disabled until validated).")  # type: ignore[union-attr]
        self._refresh_list()
        self.bindings_changed.emit()
        return res

    def cancel_form(self) -> None:
        self.name_edit.clear()
        self.warning_label.setText("Cancelled — no changes made.")

    def toggle_selected_binding(self) -> None:
        bid = self._selected_binding_id()
        if not bid:
            self.warning_label.setText("Select a binding first.")
            return
        cur = self.registry.get(bid)
        if cur is None:
            return
        res = self.registry.set_enabled(bid, not cur.enabled)
        self.warning_label.setText(res.warning if not res.ok else f"Updated '{cur.name}'.")
        self._refresh_list()
        self.bindings_changed.emit()

    def delete_selected_binding(self) -> None:
        bid = self._selected_binding_id()
        if not bid:
            self.warning_label.setText("Select a binding to delete.")
            return
        if self.registry.delete_binding(bid):
            self.warning_label.setText("Deleted binding.")
            self._refresh_list()
            self.bindings_changed.emit()

    def disable_selected_binding(self) -> None:
        bid = self._selected_binding_id()
        if not bid:
            self.warning_label.setText("Select a binding to disable.")
            return
        res = self.registry.set_enabled(bid, False)
        self.warning_label.setText(res.warning if not res.ok else "Binding disabled.")
        self._refresh_list()
        self.bindings_changed.emit()

    def preview_pose_prediction(
        self,
        model: TrainedPoseModel,
        hand: object | None,
        *,
        frame_width: float = 1.0,
        frame_height: float = 1.0,
    ) -> CustomPoseMatch:
        """Show predicted pose & action in practice with zero action dispatch."""
        self.registry.training_mode = True
        self._current_model = model
        self.last_dispatched_action = None
        match = match_pose_hand(model, hand, frame_width=frame_width, frame_height=frame_height)
        if match.accepted:
            self.preview_label.setText(
                f"Preview (no action dispatched): '{match.label}' "
                f"(dist={match.nearest_distance:.2f}, uncalibrated)"
            )
        else:
            self.preview_label.setText(
                f"Preview (no action dispatched): No gesture ({match.reason})"
            )
        return match

    def record_held_out_evaluation(
        self,
        report: EvaluationReport,
        *,
        confusing_poses: tuple[str, ...] = (),
    ) -> None:
        """Display raw held-out verification counts and note confusing poses."""
        self._last_eval_report = report
        self._confusing_poses = tuple(confusing_poses)
        extra = f" | Confusing: {', '.join(self._confusing_poses)}" if self._confusing_poses else ""
        self.eval_summary_label.setText(
            f"Held-out: total={report.total_test}, pos_ok={report.correct_positive}, "
            f"neg_rej={report.correct_negative_rejected}, fp={report.false_positives}, "
            f"fn={report.false_negatives}{extra}"
        )

    def accept_selected_binding(self) -> bool:
        """Approve selected binding only after clean held-out check; control stays Paused."""
        bid = self._selected_binding_id()
        if not bid:
            self.warning_label.setText("Select a binding to accept.")
            return False
        if self._current_model is None or self._last_eval_report is None:
            self.warning_label.setText("Run held-out verification preview before accepting.")
            return False
        if self._last_eval_report.false_positives > 0 or self._confusing_poses:
            self.registry.set_enabled(bid, False)
            self.warning_label.setText(
                "Unreliable binding kept disabled: resolve false positives / confusing poses first."
            )
            self._refresh_list()
            return False

        sample_count = len(self._current_model.vectors)
        val_res = self.registry.mark_validated(bid, sample_count)
        if not val_res.ok:
            self.warning_label.setText(val_res.warning)
            return False
        self.registry.set_enabled(bid, True)
        # Keep training_mode / Paused intact until user authorizes live control.
        self.registry.training_mode = True
        self.warning_label.setText(
            "Accepted and validated binding (control remains Paused until authorized)."
        )
        self._refresh_list()
        self.bindings_changed.emit()
        return True

    def retry_selected_binding(self) -> None:
        """Clear verification status so the user can retry capture or tuning."""
        self._last_eval_report = None
        self._confusing_poses = ()
        self.preview_label.setText("Preview (practice only — no action dispatched): none")
        self.eval_summary_label.setText("Held-out verification: reset — record new test session.")
        bid = self._selected_binding_id()
        if bid:
            self.registry.set_enabled(bid, False)
        self.warning_label.setText("Ready to retry; binding kept disabled until re-validated.")
        self._refresh_list()
        self.bindings_changed.emit()

    def revert_to_defaults(self) -> None:
        """Revert all custom gesture bindings to safe empty defaults."""
        self.registry.revert_to_defaults()
        self._current_model = None
        self._last_eval_report = None
        self._confusing_poses = ()
        self.last_dispatched_action = None
        self.preview_label.setText("Preview (practice only — no action dispatched): none")
        self.eval_summary_label.setText("Held-out verification: not run yet.")
        self.warning_label.setText("Reverted custom gestures to defaults (Paused).")
        self._refresh_list()
        self.bindings_changed.emit()

    def save_to_profile(self, path: str, profile_id: str) -> tuple[bool, str]:
        return save_profile_bundle(
            path,
            self.registry,
            profile_id,
            model=self._current_model,
            confusing_poses=self._confusing_poses,
        )

    def load_from_profile(self, path: str, profile_id: str) -> PersistenceOutcome:
        outcome = load_profile_bundle(path, self.registry, profile_id)
        if outcome.ok:
            self._current_model = outcome.model
            self._confusing_poses = outcome.confusing_poses
            if outcome.warnings:
                self.warning_label.setText(outcome.warnings[0])
            else:
                self.warning_label.setText(
                    f"Loaded {outcome.loaded_count} binding(s) (control remains Paused)."
                )
        else:
            self.warning_label.setText(f"Could not load profile bundle: {outcome.reason}")
        self._refresh_list()
        self.bindings_changed.emit()
        return outcome

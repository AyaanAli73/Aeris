"""AERIS Phase 9 Part 9.1 virtual keyboard layout & local draft panel.

Design rules:
- Places an editable draft preview ABOVE a responsive QWERTY layout.
- Includes Space, Back, Shift, Enter, 123, ABC, Cancel, and Insert controls.
- Provides Large-Key and Left-Handed Reach toggles without obscuring any
  controls at 1366x768.
- Consumes all clicks strictly inside a local ``KeyboardDraftModel``; never
  sends OS keystrokes or clicks behind the panel.
- Keeps Windows output disabled while the keyboard panel is active.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from aeris.control.dwell import (
    DEFAULT_DWELL_INTERVAL_S,
    MAX_DWELL_INTERVAL_S,
    MIN_DWELL_INTERVAL_S,
    DwellSelector,
    SelectionMethod,
)
from aeris.control.key_selection import KeyRect, KeySelector
from aeris.outputs.text_insert import InsertResult, TextInsertService
from aeris.services.draft import DraftEditor
from aeris.ui.theme import COLOR_ACCENT_TEAL_HOVER, build_stylesheet

ABC_ROWS: tuple[tuple[str, ...], ...] = (
    ("q", "w", "e", "r", "t", "y", "u", "i", "o", "p"),
    ("a", "s", "d", "f", "g", "h", "j", "k", "l"),
    ("z", "x", "c", "v", "b", "n", "m"),
)

NUM_ROWS: tuple[tuple[str, ...], ...] = (
    ("1", "2", "3", "4", "5", "6", "7", "8", "9", "0"),
    ("-", "/", ":", ";", "(", ")", "$", "&", "@"),
    (".", ",", "?", "!", "'", '"', "_"),
)


@dataclass
class KeyboardDraftState:
    """Snapshot of the local virtual keyboard draft state."""

    text: str = ""
    layout_mode: str = "ABC"  # "ABC" | "123"
    shift_enabled: bool = False
    large_keys: bool = False
    left_handed: bool = False


class KeyboardDraftModel:
    """Backward-compatible wrapper around the pure ``DraftEditor`` service."""

    def __init__(self) -> None:
        self.editor = DraftEditor()
        self.large_keys = False
        self.left_handed = False
        self.last_insert_request: str | None = None

    @property
    def text(self) -> str:
        return self.editor.text

    @text.setter
    def text(self, value: str) -> None:
        self.editor.set_text(value, record_undo=True)

    @property
    def layout_mode(self) -> str:
        return self.editor.layout_mode

    @layout_mode.setter
    def layout_mode(self, value: str) -> None:
        self.editor.set_layout_mode(value)

    @property
    def shift_enabled(self) -> bool:
        return self.editor.shift_enabled

    @shift_enabled.setter
    def shift_enabled(self, value: bool) -> None:
        self.editor.shift_enabled = bool(value)

    @property
    def last_cancelled_text(self) -> str | None:
        return self.editor.last_cancelled_text

    def type_char(self, ch: str, *, selection_id: str | None = None) -> str:
        return self.editor.type_char(ch, selection_id=selection_id)

    def space(self, *, selection_id: str | None = None) -> str:
        return self.editor.space(selection_id=selection_id)

    def backspace(self, *, selection_id: str | None = None) -> str:
        return self.editor.backspace(selection_id=selection_id)

    def enter(self, *, selection_id: str | None = None) -> str:
        return self.editor.enter(selection_id=selection_id)

    def toggle_shift(self, *, selection_id: str | None = None) -> bool:
        return self.editor.toggle_shift(selection_id=selection_id)

    def set_layout_mode(self, mode: str, *, selection_id: str | None = None) -> str:
        return self.editor.set_layout_mode(mode, selection_id=selection_id)

    def undo(self, *, selection_id: str | None = None) -> bool:
        return self.editor.undo(selection_id=selection_id)

    def cancel(self, *, selection_id: str | None = None) -> str:
        return self.editor.cancel(selection_id=selection_id)

    def request_insert(self) -> str:
        self.last_insert_request = self.editor.text
        return self.editor.text

    def snapshot(self) -> KeyboardDraftState:
        snap = self.editor.snapshot()
        return KeyboardDraftState(
            text=snap.text,
            layout_mode=snap.layout_mode,
            shift_enabled=snap.shift_enabled,
            large_keys=self.large_keys,
            left_handed=self.left_handed,
        )


class _KeyDwellOverlay(QWidget):
    """Mouse-transparent progress ring painted inside the currently dwelled key."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self._progress = 0.0
        self.hide()

    def progress(self) -> float:
        return self._progress

    def set_progress(self, progress: float) -> None:
        self._progress = max(0.0, min(1.0, float(progress)))
        if self._progress <= 0.0:
            self.hide()
        else:
            self.show()
            self.raise_()
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        if self._progress <= 0.0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        side = max(16.0, min(self.width(), self.height()) - 10.0)
        left = (self.width() - side) / 2.0
        top = (self.height() - side) / 2.0
        rect = QRectF(left, top, side, side)
        pen = QPen(QColor(COLOR_ACCENT_TEAL_HOVER), 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        span = int(round(-self._progress * 360.0 * 16.0))
        painter.drawArc(rect, 90 * 16, span)
        painter.end()


class VirtualKeyboardPanel(QFrame):
    """Self-contained PySide6 QWERTY/123 draft keyboard (internal clicks only)."""

    insert_requested = Signal(str)
    cancelled = Signal(str)
    draft_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = KeyboardDraftModel()
        # Explicitly keep Windows OS output disabled while keyboard mode is active.
        self.windows_output_enabled = False
        self._selected_key_id: str | None = None
        self._base_font_pt: dict[str, int] = {}
        self.layout_version = 1
        self.selection_method = SelectionMethod.PINCH
        self.selector = KeySelector()
        self.dwell_selector = DwellSelector(interval_s=DEFAULT_DWELL_INTERVAL_S, enabled=False)
        self._dwell_key_id: str | None = None
        self.insert_service = TextInsertService()

        self.setObjectName("PageCard")
        self.setAccessibleName("AERIS Virtual Keyboard Panel")
        self.setStyleSheet(build_stylesheet())
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.char_buttons: list[QPushButton] = []
        self._key_widgets: dict[str, QPushButton] = {}
        self._dwell_overlay = _KeyDwellOverlay(self)
        self._build_ui()
        self._render_keys()

    def _build_ui(self) -> None:
        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(16, 12, 16, 12)
        self._outer.setSpacing(10)

        # Top header bar with safety badge + Large Keys / Left-Handed Reach toggles.
        header = QHBoxLayout()
        header.setSpacing(12)

        self.mode_badge = QLabel("Keyboard Draft Mode — Local Only (OS Output OFF)", self)
        self.mode_badge.setObjectName("CameraBadge")
        self.mode_badge.setAccessibleName("Keyboard local safety status")
        header.addWidget(self.mode_badge)

        header.addStretch(1)

        self.dwell_mode_checkbox = QCheckBox("Dwell Mode", self)
        self.dwell_mode_checkbox.setObjectName("DwellModeToggle")
        self.dwell_mode_checkbox.setAccessibleName("Toggle dwell typing mode (disables pinch select)")
        self.dwell_mode_checkbox.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.dwell_mode_checkbox.toggled.connect(self._on_dwell_toggled)
        header.addWidget(self.dwell_mode_checkbox)

        self.dwell_interval_spin = QSpinBox(self)
        self.dwell_interval_spin.setObjectName("DwellIntervalSpin")
        self.dwell_interval_spin.setAccessibleName("Dwell duration in milliseconds")
        self.dwell_interval_spin.setRange(
            int(MIN_DWELL_INTERVAL_S * 1000),
            int(MAX_DWELL_INTERVAL_S * 1000),
        )
        self.dwell_interval_spin.setSingleStep(50)
        self.dwell_interval_spin.setValue(int(DEFAULT_DWELL_INTERVAL_S * 1000))
        self.dwell_interval_spin.setSuffix(" ms")
        self.dwell_interval_spin.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.dwell_interval_spin.valueChanged.connect(self.set_dwell_interval_ms)
        header.addWidget(self.dwell_interval_spin)

        self.large_keys_checkbox = QCheckBox("Large Keys", self)
        self.large_keys_checkbox.setObjectName("LargeKeysToggle")
        self.large_keys_checkbox.setAccessibleName("Toggle large keyboard keys")
        self.large_keys_checkbox.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.large_keys_checkbox.toggled.connect(self.set_large_keys)
        header.addWidget(self.large_keys_checkbox)

        self.left_handed_checkbox = QCheckBox("Left-Handed Reach", self)
        self.left_handed_checkbox.setObjectName("LeftHandedToggle")
        self.left_handed_checkbox.setAccessibleName("Toggle left-handed reach layout")
        self.left_handed_checkbox.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.left_handed_checkbox.toggled.connect(self.set_left_handed)
        header.addWidget(self.left_handed_checkbox)

        self._outer.addLayout(header)

        # Draft editor placed strictly ABOVE the QWERTY key grid.
        target_row = QHBoxLayout()
        target_row.setSpacing(8)
        self.target_label = QLabel("Target: Practice Editor (Internal) — External Insert OFF", self)
        self.target_label.setObjectName("StatusKey")
        self.target_label.setAccessibleName("Verified insert destination target")
        target_row.addWidget(self.target_label, 1)

        self.insert_feedback_label = QLabel("Draft review ready.", self)
        self.insert_feedback_label.setObjectName("MutedNote")
        self.insert_feedback_label.setAccessibleName("Insert verification feedback")
        target_row.addWidget(self.insert_feedback_label)
        self._outer.addLayout(target_row)

        self.draft_edit = QPlainTextEdit(self)
        self.draft_edit.setObjectName("KeyboardDraftEdit")
        self.draft_edit.setAccessibleName("Keyboard draft text editor")
        self.draft_edit.setPlaceholderText("Compose your draft here…")
        self.draft_edit.setMinimumHeight(86)
        self.draft_edit.setMaximumHeight(120)
        self.draft_edit.textChanged.connect(self._on_draft_edit_changed)
        self.draft_edit.cursorPositionChanged.connect(self._on_draft_cursor_changed)
        self._outer.addWidget(self.draft_edit)

        # Key grid + side action column (re-ordered for left-handed reach).
        self._body_layout = QHBoxLayout()
        self._body_layout.setSpacing(12)

        self._keys_container = QWidget(self)
        self._keys_container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._keys_layout = QVBoxLayout(self._keys_container)
        self._keys_layout.setContentsMargins(0, 0, 0, 0)
        self._keys_layout.setSpacing(8)

        self._row_layouts: list[QHBoxLayout] = []
        for row_idx in range(3):
            rl = QHBoxLayout()
            rl.setSpacing(6)
            self._row_layouts.append(rl)
            self._keys_layout.addLayout(rl)

        # Bottom utility row: 123 / ABC, Shift, Space, Back, Enter.
        self._util_row = QHBoxLayout()
        self._util_row.setSpacing(8)

        self.layout_switch_btn = self._make_key_button("123", "Switch to numbers and symbols", "layout_switch")
        self.layout_switch_btn.clicked.connect(self.toggle_layout_mode)
        self._util_row.addWidget(self.layout_switch_btn, 2)

        self.abc_return_btn = self._make_key_button("ABC", "Return to ABC letters layout", "abc_return")
        self.abc_return_btn.clicked.connect(lambda: self.set_layout_mode("ABC"))
        self._util_row.addWidget(self.abc_return_btn, 2)

        self.shift_btn = self._make_key_button("Shift", "Toggle uppercase Shift", "shift")
        self.shift_btn.setCheckable(True)
        self.shift_btn.clicked.connect(self.toggle_shift)
        self._util_row.addWidget(self.shift_btn, 2)

        self.space_btn = self._make_key_button("Space", "Insert space character", "space")
        self.space_btn.clicked.connect(self._on_space)
        self._util_row.addWidget(self.space_btn, 5)

        self.back_btn = self._make_key_button("Back", "Delete last character", "back")
        self.back_btn.clicked.connect(self._on_backspace)
        self._util_row.addWidget(self.back_btn, 2)

        self.enter_btn = self._make_key_button("Enter", "Insert new line", "enter")
        self.enter_btn.clicked.connect(self._on_enter)
        self._util_row.addWidget(self.enter_btn, 2)

        self._keys_layout.addLayout(self._util_row)

        # Dedicated action panel (Cancel + Insert).
        self._actions_frame = QFrame(self)
        self._actions_frame.setObjectName("ActionsColumn")
        self._actions_frame.setMinimumWidth(148)
        self._actions_frame.setMaximumWidth(190)
        actions_layout = QVBoxLayout(self._actions_frame)
        actions_layout.setContentsMargins(6, 0, 6, 0)
        actions_layout.setSpacing(10)

        self.insert_btn = QPushButton("Insert", self._actions_frame)
        self.insert_btn.setObjectName("KbInsertButton")
        self.insert_btn.setAccessibleName("Request Insert draft into verified editor")
        self.insert_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.insert_btn.setMinimumHeight(54)
        self.insert_btn.clicked.connect(self._on_insert)
        actions_layout.addWidget(self.insert_btn)
        self._key_widgets["insert"] = self.insert_btn

        self.cancel_btn = QPushButton("Cancel", self._actions_frame)
        self.cancel_btn.setObjectName("KbCancelButton")
        self.cancel_btn.setAccessibleName("Cancel and clear draft")
        self.cancel_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.cancel_btn.setMinimumHeight(54)
        self.cancel_btn.clicked.connect(self._on_cancel)
        actions_layout.addWidget(self.cancel_btn)
        self._key_widgets["cancel"] = self.cancel_btn

        self.undo_btn = QPushButton("Undo", self._actions_frame)
        self.undo_btn.setObjectName("KbUndoButton")
        self.undo_btn.setProperty("class", "kb-key")
        self.undo_btn.setAccessibleName("Undo last draft edit")
        self.undo_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.undo_btn.setMinimumHeight(48)
        self.undo_btn.setEnabled(False)
        self.undo_btn.clicked.connect(self._on_undo)
        actions_layout.addWidget(self.undo_btn)
        self._key_widgets["undo"] = self.undo_btn

        self.copy_btn = QPushButton("Copy Draft", self._actions_frame)
        self.copy_btn.setObjectName("KbCopyButton")
        self.copy_btn.setProperty("class", "kb-key")
        self.copy_btn.setAccessibleName("Copy draft manually to clipboard")
        self.copy_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.copy_btn.setMinimumHeight(44)
        self.copy_btn.clicked.connect(self._on_manual_copy)
        actions_layout.addWidget(self.copy_btn)
        self._key_widgets["copy"] = self.copy_btn

        actions_layout.addStretch(1)

        self._status_label = QLabel("Layout: ABC | Ready", self)
        self._status_label.setObjectName("MutedNote")
        self._status_label.setWordWrap(True)
        actions_layout.addWidget(self._status_label)

        self._body_layout.addWidget(self._keys_container, 1)
        self._body_layout.addWidget(self._actions_frame, 0)
        self._outer.addLayout(self._body_layout, 1)

    def _make_key_button(self, label: str, accessible_name: str, key_id: str) -> QPushButton:
        btn = QPushButton(label, self._keys_container)
        btn.setProperty("class", "kb-key")
        btn.setProperty("selected", False)
        btn.setAccessibleName(accessible_name)
        btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        btn.setMinimumHeight(46)
        self._key_widgets[key_id] = btn
        return btn

    def _clear_char_rows(self) -> None:
        self.char_buttons.clear()
        for key in list(self._key_widgets.keys()):
            if key.startswith("char:"):
                self._key_widgets.pop(key, None)
        for rl in self._row_layouts:
            while rl.count():
                item = rl.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()

    def _render_keys(self) -> None:
        self._selected_key_id = None
        self._base_font_pt.clear()
        self.layout_version += 1
        if self.selector.pending_key_id is not None:
            self.selector.clear_pending("layout_changed", require_open=True)
        self.set_dwell_progress(None, 0.0)
        self.dwell_selector.cancel("layout_changed")
        self._clear_char_rows()
        rows = ABC_ROWS if self.model.layout_mode == "ABC" else NUM_ROWS
        min_h = 60 if self.model.large_keys else 46
        font_pt = 16 if self.model.large_keys else 13

        for row_idx, row_chars in enumerate(rows):
            rl = self._row_layouts[row_idx]
            for ch in row_chars:
                disp = ch.upper() if (self.model.layout_mode == "ABC" and self.model.shift_enabled) else ch
                key_id = f"char:{ch}"
                btn = self._make_key_button(disp, f"Key {disp}", key_id)
                btn.setMinimumHeight(min_h)
                font = btn.font()
                font.setPointSize(font_pt)
                btn.setFont(font)
                self._base_font_pt[key_id] = font_pt
                # Bind character explicitly without loop-capture bug.
                btn.clicked.connect(lambda _checked=False, c=ch: self._on_char_key(c))
                rl.addWidget(btn, 1)
                self.char_buttons.append(btn)

        for util_id in ("layout_switch", "abc_return", "shift", "space", "back", "enter"):
            w = self._key_widgets[util_id]
            w.setMinimumHeight(min_h)
            self._base_font_pt[util_id] = max(11, w.font().pointSize())
        for act_id in ("insert", "cancel", "undo", "copy"):
            w = self._key_widgets[act_id]
            self._base_font_pt[act_id] = max(11, w.font().pointSize())

        self.shift_btn.setChecked(self.model.shift_enabled)
        self.shift_btn.setEnabled(self.model.layout_mode == "ABC")
        self.layout_switch_btn.setText("ABC" if self.model.layout_mode == "123" else "123")
        self.abc_return_btn.setEnabled(self.model.layout_mode == "123")

        self._update_status_label()

    def _update_status_label(self) -> None:
        shift_txt = "ON" if self.model.shift_enabled else "OFF"
        size_txt = "Large" if self.model.large_keys else "Standard"
        hand_txt = "Left" if self.model.left_handed else "Right"
        self._status_label.setText(
            f"Layout: {self.model.layout_mode} | Shift: {shift_txt}\nKeys: {size_txt} | Side: {hand_txt}"
        )

    def _sync_draft_widget(self) -> None:
        if self.draft_edit.toPlainText() != self.model.text:
            self.draft_edit.blockSignals(True)
            self.draft_edit.setPlainText(self.model.text)
            cursor = self.draft_edit.textCursor()
            pos = max(0, min(len(self.model.text), self.model.editor.caret))
            cursor.setPosition(pos)
            self.draft_edit.setTextCursor(cursor)
            self.draft_edit.blockSignals(False)
        self.undo_btn.setEnabled(self.model.editor.snapshot().can_undo)
        self.draft_changed.emit(self.model.text)

    def _on_draft_edit_changed(self) -> None:
        # Keep model and caret synchronized when user types with a physical keyboard.
        pos = self.draft_edit.textCursor().position()
        self.model.editor.set_text(self.draft_edit.toPlainText(), record_undo=True, caret=pos)
        self.undo_btn.setEnabled(self.model.editor.snapshot().can_undo)
        self.draft_changed.emit(self.model.text)

    def _on_draft_cursor_changed(self) -> None:
        self.model.editor.set_caret(self.draft_edit.textCursor().position())

    def _on_char_key(self, ch: str) -> None:
        prev_shift = self.model.shift_enabled
        self.model.type_char(ch)
        self._sync_draft_widget()
        if prev_shift != self.model.shift_enabled:
            self._render_keys()

    def _on_space(self) -> None:
        self.model.space()
        self._sync_draft_widget()

    def _on_backspace(self) -> None:
        self.model.backspace()
        self._sync_draft_widget()

    def _on_enter(self) -> None:
        self.model.enter()
        self._sync_draft_widget()

    def _on_undo(self) -> None:
        if self.model.undo():
            self._sync_draft_widget()
            self._render_keys()

    def _on_cancel(self) -> None:
        cleared = self.model.text
        self.model.cancel()
        self._sync_draft_widget()
        self._render_keys()
        if cleared:
            self._status_label.setText("Draft cleared — press Undo to restore.")
        self.cancelled.emit(cleared)

    def _on_insert(self) -> None:
        payload = self.model.request_insert()
        # Local signal only — never sends OS keystrokes from this panel.
        self.insert_requested.emit(payload)

    def _on_manual_copy(self) -> None:
        # Deliberate manual copy only (never silently overwrites clipboard on failure).
        from PySide6.QtWidgets import QApplication

        text = self.insert_service.build_manual_copy_text(self.model.text)
        app = QApplication.instance()
        if app is not None:
            app.clipboard().setText(text)
        self.insert_feedback_label.setText(f"Copied draft ({len(text)} chars) manually.")

    def set_target_label(self, label: str) -> None:
        self.target_label.setText(label)

    def perform_verified_insert(
        self,
        *,
        external: bool,
        confirmation_id: str,
        epoch: int,
        current_epoch: int,
        session_active: bool = True,
        lock_valid: bool = True,
        hotkey_ready: bool = True,
    ) -> InsertResult:
        """Execute guarded Insert keeping draft intact whenever blocked."""
        from aeris.control.session import SessionMode

        text = self.model.text
        if external:
            res = self.insert_service.insert_to_external(
                text,
                confirmation_id=confirmation_id,
                epoch=epoch,
                current_epoch=current_epoch,
                session_active=session_active,
                lock_valid=lock_valid,
                hotkey_ready=hotkey_ready,
                mode=SessionMode.KEYBOARD,
            )
        else:
            res = self.insert_service.insert_to_practice(
                text,
                confirmation_id=confirmation_id,
                epoch=epoch,
                current_epoch=current_epoch,
                session_active=session_active,
                mode=SessionMode.KEYBOARD,
            )

        if res.inserted:
            self.insert_feedback_label.setText(f"Inserted once to {res.destination}.")
            if not res.keep_draft:
                self.model.editor.reset()
                self._sync_draft_widget()
        else:
            extra = " — use Copy Draft manually." if res.offer_manual_copy else ""
            self.insert_feedback_label.setText(f"Blocked ({res.reason}): draft kept{extra}")
        return res

    def toggle_shift(self) -> None:
        self.model.toggle_shift()
        self._render_keys()

    def set_layout_mode(self, mode: str) -> None:
        self.model.set_layout_mode(mode)
        self._render_keys()

    def toggle_layout_mode(self) -> None:
        next_mode = "ABC" if self.model.layout_mode == "123" else "123"
        self.set_layout_mode(next_mode)

    def set_large_keys(self, enabled: bool) -> None:
        self.model.large_keys = bool(enabled)
        self._render_keys()

    def set_left_handed(self, enabled: bool) -> None:
        self.model.left_handed = bool(enabled)
        self.layout_version += 1
        if self.selector.pending_key_id is not None:
            self.selector.clear_pending("layout_changed", require_open=True)
        # Re-order actions column to left side for left-handed reach.
        self._body_layout.removeWidget(self._keys_container)
        self._body_layout.removeWidget(self._actions_frame)
        if self.model.left_handed:
            self._body_layout.addWidget(self._actions_frame, 0)
            self._body_layout.addWidget(self._keys_container, 1)
        else:
            self._body_layout.addWidget(self._keys_container, 1)
            self._body_layout.addWidget(self._actions_frame, 0)
        self._update_status_label()

    def set_selected_key(self, key_id: str | None) -> None:
        """Visibly highlight the hovered key with a border AND enlarged letter."""
        if self._selected_key_id and self._selected_key_id in self._key_widgets:
            prev = self._key_widgets[self._selected_key_id]
            prev.setProperty("selected", False)
            base_pt = self._base_font_pt.get(self._selected_key_id)
            if base_pt is not None:
                font = prev.font()
                font.setPointSize(base_pt)
                prev.setFont(font)
            prev.style().unpolish(prev)
            prev.style().polish(prev)
        self._selected_key_id = key_id
        if key_id and key_id in self._key_widgets:
            cur = self._key_widgets[key_id]
            cur.setProperty("selected", True)
            base_pt = self._base_font_pt.get(key_id, max(12, cur.font().pointSize()))
            font = cur.font()
            font.setPointSize(base_pt + 4)
            cur.setFont(font)
            cur.style().unpolish(cur)
            cur.style().polish(cur)

    def key_rects(self) -> tuple[KeyRect, ...]:
        """Return visible key hit-boxes in VirtualKeyboardPanel logical coordinates."""
        rects: list[KeyRect] = []
        for key_id, btn in self._key_widgets.items():
            if not btn.isVisible():
                continue
            tl = btn.mapTo(self, btn.rect().topLeft())
            br = btn.mapTo(self, btn.rect().bottomRight())
            rects.append(
                KeyRect(
                    key_id=key_id,
                    label=btn.text(),
                    left=float(tl.x()),
                    top=float(tl.y()),
                    right=float(br.x()),
                    bottom=float(br.y()),
                )
            )
        return tuple(rects)

    def activate_key_id(self, key_id: str) -> bool:
        """Commit one selected key strictly into the local draft model (no OS click)."""
        if key_id.startswith("char:"):
            self._on_char_key(key_id[5:])
            return True
        if key_id == "space":
            self._on_space()
            return True
        if key_id == "back":
            self._on_backspace()
            return True
        if key_id == "enter":
            self._on_enter()
            return True
        if key_id == "shift":
            self.toggle_shift()
            return True
        if key_id == "layout_switch":
            self.toggle_layout_mode()
            return True
        if key_id == "abc_return":
            self.set_layout_mode("ABC")
            return True
        if key_id == "undo":
            self._on_undo()
            return True
        if key_id == "cancel":
            self._on_cancel()
            return True
        if key_id == "insert":
            self._on_insert()
            return True
        return False

    def _on_dwell_toggled(self, checked: bool) -> None:
        self.set_selection_method(SelectionMethod.DWELL if checked else SelectionMethod.PINCH)

    def set_selection_method(self, method: SelectionMethod) -> None:
        """Mutually exclusive switch between PINCH and DWELL key selection."""
        self.selection_method = method
        if method is SelectionMethod.DWELL:
            self.selector.clear_pending("switched_to_dwell", require_open=True)
            self.dwell_selector.enabled = True
        else:
            self.dwell_selector.enabled = False
            self.dwell_selector.cancel("switched_to_pinch")
            self.set_dwell_progress(None, 0.0)
        if self.dwell_mode_checkbox.isChecked() != (method is SelectionMethod.DWELL):
            self.dwell_mode_checkbox.blockSignals(True)
            self.dwell_mode_checkbox.setChecked(method is SelectionMethod.DWELL)
            self.dwell_mode_checkbox.blockSignals(False)
        self._update_status_label()

    def set_dwell_interval_ms(self, interval_ms: int) -> None:
        self.dwell_selector.set_interval_s(float(interval_ms) / 1000.0)
        self._update_status_label()

    def set_dwell_progress(self, key_id: str | None, progress: float) -> None:
        """Draw or hide the dwell progress ring strictly inside ``key_id``."""
        if not key_id or progress <= 0.0 or key_id not in self._key_widgets:
            self._dwell_key_id = None
            self._dwell_overlay.set_progress(0.0)
            return
        btn = self._key_widgets[key_id]
        if not btn.isVisible():
            self._dwell_key_id = None
            self._dwell_overlay.set_progress(0.0)
            return
        self._dwell_key_id = key_id
        tl = btn.mapTo(self, btn.rect().topLeft())
        self._dwell_overlay.setGeometry(tl.x(), tl.y(), btn.width(), btn.height())
        self._dwell_overlay.set_progress(progress)

    def dwell_progress(self) -> float:
        return self._dwell_overlay.progress()

    def clear_pending_selection(self, reason: str = "stopped") -> None:
        """Clear pending pinch selection, dwell progress, and hover highlight."""
        self.selector.clear_pending(reason, require_open=True)
        self.dwell_selector.cancel(reason)
        self.set_dwell_progress(None, 0.0)
        self.set_selected_key(None)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.layout_version += 1
        if self.selector.pending_key_id is not None:
            self.selector.clear_pending("resized", require_open=True)
        self.dwell_selector.cancel("resized")
        self.set_dwell_progress(None, 0.0)

    def hideEvent(self, event) -> None:  # noqa: N802
        self.clear_pending_selection("hidden")
        super().hideEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.clear_pending_selection("esc_pressed")
            event.accept()
            return
        super().keyPressEvent(event)

    def all_control_widgets(self) -> list[QWidget]:
        """Return every interactive control button and draft editor for bounds checks."""
        controls: list[QWidget] = [
            self.draft_edit,
            self.dwell_mode_checkbox,
            self.dwell_interval_spin,
            self.large_keys_checkbox,
            self.left_handed_checkbox,
            *self._key_widgets.values(),
        ]
        return controls

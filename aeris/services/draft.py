"""Pure ephemeral draft editor with bounded undo history (Phase 9 Part 9.4).

Design rules:
- Standard-library only (no Qt, OpenCV, MediaPipe, disk I/O, or OS input).
- Ephemeral in-memory draft supporting English, Roman Hindi, numbers,
  punctuation, and Unicode text safely without requiring an OS IME.
- Editing unit is explicitly **one Unicode code point** (Python ``str`` index);
  multi-codepoint grapheme cluster handling is intentionally noted as incomplete.
- Implements shift-once capitalization, Space, Back, Enter (newline), ABC/123
  layer switching, bounded draft length, bounded undo stack, Cancel, and full
  reset.
- Deduplicates repeated ``selection_id`` values so replayed pinch/dwell commits
  cannot produce duplicate edits.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MAX_DRAFT_CHARS = 2000
DEFAULT_MAX_UNDO_HISTORY = 100
EDITING_UNIT = "unicode_code_point"


@dataclass(frozen=True)
class DraftSnapshot:
    """Immutable view of the current draft editor state."""

    text: str
    caret: int
    layout_mode: str
    shift_enabled: bool
    can_undo: bool
    undo_depth: int
    truncated: bool
    editing_unit: str = EDITING_UNIT


class DraftEditor:
    """Stateful local draft editor with bounded text, undo stack, and dedup."""

    def __init__(
        self,
        *,
        max_chars: int = DEFAULT_MAX_DRAFT_CHARS,
        max_undo_history: int = DEFAULT_MAX_UNDO_HISTORY,
    ) -> None:
        if max_chars < 1:
            raise ValueError("max_chars must be >= 1.")
        if max_undo_history < 1:
            raise ValueError("max_undo_history must be >= 1.")
        self.max_chars = int(max_chars)
        self.max_undo_history = int(max_undo_history)

        self.text = ""
        self.caret = 0
        self.layout_mode = "ABC"
        self.shift_enabled = False
        self.truncated = False
        self.last_cancelled_text: str | None = None

        self._undo_stack: list[tuple[str, int, str, bool]] = []
        self._seen_selection_ids: set[str] = set()

    def _is_duplicate(self, selection_id: str | None) -> bool:
        if selection_id is None:
            return False
        if selection_id in self._seen_selection_ids:
            return True
        self._seen_selection_ids.add(selection_id)
        return False

    def _push_undo(self) -> None:
        self._undo_stack.append((self.text, self.caret, self.layout_mode, self.shift_enabled))
        if len(self._undo_stack) > self.max_undo_history:
            del self._undo_stack[0]

    def set_caret(self, index: int) -> int:
        self.caret = max(0, min(len(self.text), int(index)))
        return self.caret

    def _insert_at_caret(self, value: str) -> str:
        if not value:
            return self.text
        remaining = self.max_chars - len(self.text)
        if remaining <= 0:
            self.truncated = True
            return self.text
        chunk = value[:remaining]
        if len(chunk) < len(value):
            self.truncated = True
        else:
            self.truncated = False
        self._push_undo()
        before = self.text[: self.caret]
        after = self.text[self.caret :]
        self.text = before + chunk + after
        self.caret += len(chunk)
        return self.text

    def type_char(self, ch: str, *, selection_id: str | None = None) -> str:
        if self._is_duplicate(selection_id):
            return self.text
        out = ch.upper() if (self.layout_mode == "ABC" and self.shift_enabled and ch.isalpha()) else ch
        self._insert_at_caret(out)
        if self.shift_enabled and ch.isalpha():
            self.shift_enabled = False
        return self.text

    def insert_text(self, value: str, *, selection_id: str | None = None) -> str:
        if self._is_duplicate(selection_id):
            return self.text
        return self._insert_at_caret(value)

    def space(self, *, selection_id: str | None = None) -> str:
        if self._is_duplicate(selection_id):
            return self.text
        return self._insert_at_caret(" ")

    def enter(self, *, selection_id: str | None = None) -> str:
        if self._is_duplicate(selection_id):
            return self.text
        return self._insert_at_caret("\n")

    def backspace(self, *, selection_id: str | None = None) -> str:
        if self._is_duplicate(selection_id):
            return self.text
        if not self.text or self.caret <= 0:
            return self.text
        self._push_undo()
        # Editing unit: one Unicode code point before caret.
        self.text = self.text[: self.caret - 1] + self.text[self.caret :]
        self.caret -= 1
        self.truncated = False
        return self.text

    def toggle_shift(self, *, selection_id: str | None = None) -> bool:
        if self._is_duplicate(selection_id):
            return self.shift_enabled
        if self.layout_mode != "ABC":
            self.shift_enabled = False
            return False
        self.shift_enabled = not self.shift_enabled
        return self.shift_enabled

    def set_layout_mode(self, mode: str, *, selection_id: str | None = None) -> str:
        if mode not in ("ABC", "123"):
            raise ValueError(f"Unsupported keyboard layout mode: {mode!r}")
        if self._is_duplicate(selection_id):
            return self.layout_mode
        self.layout_mode = mode
        if mode == "123":
            self.shift_enabled = False
        return self.layout_mode

    def set_text(
        self,
        new_text: str,
        *,
        record_undo: bool = True,
        caret: int | None = None,
    ) -> str:
        clipped = new_text[: self.max_chars]
        self.truncated = len(new_text) > self.max_chars
        if record_undo and clipped != self.text:
            self._push_undo()
        self.text = clipped
        if caret is None:
            self.caret = len(self.text)
        else:
            self.caret = max(0, min(len(self.text), int(caret)))
        return self.text

    def undo(self, *, selection_id: str | None = None) -> bool:
        if self._is_duplicate(selection_id):
            return False
        if not self._undo_stack:
            return False
        prev_text, prev_caret, prev_mode, prev_shift = self._undo_stack.pop()
        self.text = prev_text
        self.caret = max(0, min(len(self.text), prev_caret))
        self.layout_mode = prev_mode
        self.shift_enabled = prev_shift
        self.truncated = False
        return True

    def cancel(self, *, selection_id: str | None = None) -> str:
        if self._is_duplicate(selection_id):
            return self.text
        self.last_cancelled_text = self.text
        if self.text:
            # Record undo snapshot so accidental Cancel can be recovered in one tap.
            self._push_undo()
        self.text = ""
        self.caret = 0
        self.shift_enabled = False
        self.layout_mode = "ABC"
        self.truncated = False
        return self.text

    def reset(self) -> None:
        """Clear draft text, caret, undo history, and deduplication IDs."""
        self.text = ""
        self.caret = 0
        self.layout_mode = "ABC"
        self.shift_enabled = False
        self.truncated = False
        self.last_cancelled_text = None
        self._undo_stack.clear()
        self._seen_selection_ids.clear()

    def snapshot(self) -> DraftSnapshot:
        return DraftSnapshot(
            text=self.text,
            caret=self.caret,
            layout_mode=self.layout_mode,
            shift_enabled=self.shift_enabled,
            can_undo=bool(self._undo_stack),
            undo_depth=len(self._undo_stack),
            truncated=self.truncated,
            editing_unit=EDITING_UNIT,
        )

"""Conservative offline local voice-command parser (Phase 11 Part 11.2).

Design rules:
- Pure standard-library module (no Qt, OpenCV, network, shell, or OS input).
- Explicit small dictionary covering English & Hindi/Hinglish equivalents for
  safe local actions (``NEXT_SLIDE``, ``PREV_SLIDE``, ``PAUSE``, ``UNDO``).
- Exact match only after conservative normalization; rejects negations,
  partial/extended sentences, similar words, and unknown intents (returning
  ``needs_review=True`` so the user can review the transcript).
- Vision/voice ``PAUSE`` can revoke control but NEVER substitutes for the
  physical global Emergency Stop (``STOP`` is intentionally absent here).
- No arbitrary shell strings or external action execution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from aeris.control.session import SessionMode


class LocalVoiceCommand(str, Enum):
    """Explicitly allowed offline local voice commands (no STOP / no shell)."""

    NONE = "none"
    NEXT_SLIDE = "next_slide"
    PREV_SLIDE = "prev_slide"
    PAUSE = "pause"
    UNDO = "undo"


COMMAND_PHRASES: dict[str, LocalVoiceCommand] = {
    # English
    "next slide": LocalVoiceCommand.NEXT_SLIDE,
    "previous slide": LocalVoiceCommand.PREV_SLIDE,
    "prev slide": LocalVoiceCommand.PREV_SLIDE,
    "pause": LocalVoiceCommand.PAUSE,
    "pause control": LocalVoiceCommand.PAUSE,
    "undo": LocalVoiceCommand.UNDO,
    # Hindi / Hinglish equivalents
    "agli slide": LocalVoiceCommand.NEXT_SLIDE,
    "agla slide": LocalVoiceCommand.NEXT_SLIDE,
    "agali slide": LocalVoiceCommand.NEXT_SLIDE,
    "aage slide": LocalVoiceCommand.NEXT_SLIDE,
    "अगली स्लाइड": LocalVoiceCommand.NEXT_SLIDE,
    "pichli slide": LocalVoiceCommand.PREV_SLIDE,
    "pichla slide": LocalVoiceCommand.PREV_SLIDE,
    "peeche slide": LocalVoiceCommand.PREV_SLIDE,
    "पिछली स्लाइड": LocalVoiceCommand.PREV_SLIDE,
    "ruko": LocalVoiceCommand.PAUSE,
    "roko": LocalVoiceCommand.PAUSE,
    "pause karo": LocalVoiceCommand.PAUSE,
    "रुक जाओ": LocalVoiceCommand.PAUSE,
    "रुको": LocalVoiceCommand.PAUSE,
    "undo karo": LocalVoiceCommand.UNDO,
    "wapas": LocalVoiceCommand.UNDO,
}

NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "not",
        "no",
        "never",
        "dont",
        "don't",
        "mat",
        "nahi",
        "nahin",
        "मत",
        "नहीं",
        "ना",
    }
)

MODE_ALLOWED_VOICE_COMMANDS: dict[SessionMode, frozenset[LocalVoiceCommand]] = {
    SessionMode.SLIDES: frozenset(
        {
            LocalVoiceCommand.NEXT_SLIDE,
            LocalVoiceCommand.PREV_SLIDE,
            LocalVoiceCommand.PAUSE,
        }
    ),
    SessionMode.DRAW: frozenset({LocalVoiceCommand.UNDO, LocalVoiceCommand.PAUSE}),
    SessionMode.KEYBOARD: frozenset({LocalVoiceCommand.UNDO, LocalVoiceCommand.PAUSE}),
    SessionMode.PRACTICE: frozenset({LocalVoiceCommand.PAUSE}),
    SessionMode.DESKTOP: frozenset({LocalVoiceCommand.PAUSE}),
}

_TRAILING_PUNCT_RE = re.compile(r"[.!?।,;:\s]+$")
_LEADING_PUNCT_RE = re.compile(r"^[.!?।,;:\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class VoiceCommandProposal:
    """Immutable local command proposal bound to source event, mode & epoch."""

    event_id: str
    command: LocalVoiceCommand
    raw_transcript: str
    normalized_text: str
    epoch: int
    sequence: int
    mode: SessionMode
    needs_review: bool
    reason: str


def normalize_transcript(raw: str) -> str:
    """Lowercase, trim outer punctuation, and collapse internal whitespace."""
    if not isinstance(raw, str):
        return ""
    cleaned = _MULTI_SPACE_RE.sub(" ", raw.strip().lower())
    cleaned = _LEADING_PUNCT_RE.sub("", cleaned)
    cleaned = _TRAILING_PUNCT_RE.sub("", cleaned)
    return cleaned.strip()


def parse_local_voice_command(
    raw_transcript: str,
    *,
    event_id: str,
    epoch: int,
    sequence: int,
    mode: SessionMode,
) -> VoiceCommandProposal:
    """Conservatively match an exact offline command; reject ambiguity/negation."""
    norm = normalize_transcript(raw_transcript)
    if not norm:
        return VoiceCommandProposal(
            event_id=event_id,
            command=LocalVoiceCommand.NONE,
            raw_transcript=raw_transcript,
            normalized_text=norm,
            epoch=epoch,
            sequence=sequence,
            mode=mode,
            needs_review=True,
            reason="empty_transcript",
        )

    tokens = set(norm.split(" "))
    if tokens & NEGATION_TOKENS:
        return VoiceCommandProposal(
            event_id=event_id,
            command=LocalVoiceCommand.NONE,
            raw_transcript=raw_transcript,
            normalized_text=norm,
            epoch=epoch,
            sequence=sequence,
            mode=mode,
            needs_review=True,
            reason="negated_command",
        )

    matched = COMMAND_PHRASES.get(norm)
    if matched is None:
        return VoiceCommandProposal(
            event_id=event_id,
            command=LocalVoiceCommand.NONE,
            raw_transcript=raw_transcript,
            normalized_text=norm,
            epoch=epoch,
            sequence=sequence,
            mode=mode,
            needs_review=True,
            reason="unrecognized_phrase_review",
        )

    allowed = MODE_ALLOWED_VOICE_COMMANDS.get(mode, frozenset())
    if matched not in allowed:
        return VoiceCommandProposal(
            event_id=event_id,
            command=matched,
            raw_transcript=raw_transcript,
            normalized_text=norm,
            epoch=epoch,
            sequence=sequence,
            mode=mode,
            needs_review=True,
            reason="command_not_allowed_for_mode",
        )

    return VoiceCommandProposal(
        event_id=event_id,
        command=matched,
        raw_transcript=raw_transcript,
        normalized_text=norm,
        epoch=epoch,
        sequence=sequence,
        mode=mode,
        needs_review=False,
        reason="matched_local_command",
    )

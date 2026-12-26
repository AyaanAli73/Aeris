"""Explicit, deliberate Resume rule after loss or pause (Phase 7 Part 7.5).

Design rules:
- ``DEFAULT_RESUME_DWELL_S = 1.2`` is a trial value for holding the hand inside
  the dedicated internal Resume target before reactivation.
- Leaving the Resume target resets dwell progress immediately to ``0.0``.
- After tracking loss, a clear match returns only to ``SessionState.READY``.
- Reactivation from ``READY`` requires a neutral pose, no active pinch, and an
  explicit Resume action (either ``>= 1.2 s`` uninterrupted dwell or a manual
  button click).
- ``STOPPED`` never resumes from dwell or vision callbacks; it requires an
  explicit manual ``RESTART`` (which returns to ``PAUSED`` with a fresh epoch).
- Reactivation resets filter/pinch/swipe/dwell history via ``on_reset_history``,
  assigns a fresh session epoch, suppresses desktop clicks for the resume
  transition itself, and keeps ordinary gestures disarmed until a clean
  unpinched frame is seen post-resume.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from aeris.control.session import ControlEvent, ControlStateMachine, SessionState, TransitionResult
from aeris.outputs.input_ledger import InputLedger

DEFAULT_RESUME_DWELL_S = 1.2
LOST_GUIDANCE_MESSAGE = "Face the band towards the camera."
STOPPED_GUIDANCE_MESSAGE = "Manual restart required."
WAITING_NEUTRAL_MESSAGE = "Open your hand (neutral pose, no pinch) to resume."
READY_RESUME_MESSAGE = "Hold on the Resume target for 1.2 s to resume."
ACTIVE_CONTROL_MESSAGE = "Control active."
PAUSED_GUIDANCE_MESSAGE = "Paused — select Start when ready."
SEARCHING_GUIDANCE_MESSAGE = "Searching for the ID 07 wrist marker."


class ResumeStatus(str, Enum):
    """High-level recovery and resume status exposed to the UI."""

    IDLE = "idle"
    LOST = "lost"
    STOPPED = "stopped"
    WAITING_NEUTRAL = "waiting_neutral"
    READY_TO_RESUME = "ready_to_resume"
    DWELLING = "dwelling"
    ACTIVE = "active"


@dataclass(frozen=True)
class ResumeSnapshot:
    """Immutable snapshot returned on every ResumeController update."""

    status: ResumeStatus
    session_state: SessionState
    epoch: int
    dwell_progress: float
    dwell_elapsed_s: float
    can_resume: bool
    resumed_this_step: bool
    gesture_rearmed: bool
    desktop_click_suppressed: bool
    reason: str
    guidance: str


def _guidance_for_state(state: SessionState) -> str:
    if state is SessionState.LOST:
        return LOST_GUIDANCE_MESSAGE
    if state is SessionState.STOPPED:
        return STOPPED_GUIDANCE_MESSAGE
    if state is SessionState.READY:
        return READY_RESUME_MESSAGE
    if state is SessionState.ACTIVE:
        return ACTIVE_CONTROL_MESSAGE
    if state is SessionState.SEARCHING:
        return SEARCHING_GUIDANCE_MESSAGE
    return PAUSED_GUIDANCE_MESSAGE


class ResumeController:
    """Pure, fake-clock-testable controller enforcing safe recovery and resume."""

    def __init__(
        self,
        state_machine: ControlStateMachine,
        *,
        dwell_s: float = DEFAULT_RESUME_DWELL_S,
        clock: Callable[[], float] = time.monotonic,
        on_reset_history: Callable[[], None] | None = None,
        ledger: InputLedger | None = None,
    ) -> None:
        if dwell_s <= 0.0 or not math.isfinite(dwell_s):
            raise ValueError("dwell_s must be a positive finite number.")
        self._sm = state_machine
        self.dwell_s = float(dwell_s)
        self._clock = clock
        self._on_reset_history = on_reset_history
        self._ledger = ledger

        self._dwell_started_s: float | None = None
        self._dwell_consumed = False
        self._gesture_rearmed = False
        self._saw_pinch_during_recovery = False
        self._last_sequence: int | None = None

        self.history_reset_count = 0
        self.event_log: list[dict[str, object]] = []
        self._log_event("startup", self._sm.session.state, self._sm.session.epoch, "initialized")

    def _log_event(
        self,
        kind: str,
        state: SessionState,
        epoch: int,
        reason: str,
    ) -> None:
        self.event_log.append(
            {
                "kind": kind,
                "state": state.value,
                "epoch": epoch,
                "reason": reason,
            }
        )

    def _reset_dwell(self) -> None:
        self._dwell_started_s = None

    def reset_histories(self) -> None:
        """Invoke filter/pinch/swipe/dwell reset callback and track count."""
        self.history_reset_count += 1
        if self._on_reset_history is not None:
            self._on_reset_history()

    def _release_blocker_reason(self) -> str | None:
        if self._ledger is None:
            return None
        if self._ledger.desktop_latched_disabled:
            return "release_failure_latched"
        if self._ledger.owned_inputs():
            return "owned_inputs_still_held"
        if self._ledger.failed_releases():
            return "missing_release"
        return None

    def can_enable_desktop(
        self,
        *,
        watchdog_ok: bool = True,
        hotkey_ok: bool = True,
        pending_old_actions: int = 0,
    ) -> tuple[bool, str]:
        """Return whether desktop output may be enabled under Phase 7 safety rules."""
        blocker = self._release_blocker_reason()
        if blocker is not None:
            return False, blocker
        if pending_old_actions > 0:
            return False, "old_action_pending"
        if not watchdog_ok:
            return False, "watchdog_not_ready"
        if not hotkey_ok:
            return False, "emergency_hotkey_unavailable"
        if self._sm.session.state is not SessionState.ACTIVE:
            return False, f"state_not_active:{self._sm.session.state.value}"
        if not self._gesture_rearmed:
            return False, "awaiting_post_resume_release"
        return True, "ok"

    def is_gesture_allowed(self, *, pinch_active: bool) -> bool:
        """True only after active state is reached AND gestures have re-armed."""
        if self._sm.session.state is not SessionState.ACTIVE:
            return False
        if not self._gesture_rearmed:
            return False
        return pinch_active

    def restart_from_stopped(self) -> TransitionResult:
        """Explicit manual restart from STOPPED back to a fresh PAUSED epoch."""
        res = self._sm.transition(ControlEvent.RESTART)
        if res.accepted:
            self._reset_dwell()
            self._dwell_consumed = False
            self._gesture_rearmed = False
            self._saw_pinch_during_recovery = False
            self._last_sequence = None
            self.reset_histories()
            self._log_event("manual_restart", res.session.state, res.session.epoch, res.reason)
        return res

    def _complete_reactivation(
        self,
        *,
        elapsed_s: float,
        reason: str,
    ) -> ResumeSnapshot:
        self._reset_dwell()
        self._dwell_consumed = True
        self._gesture_rearmed = False
        self._last_sequence = None
        self.reset_histories()
        res = self._sm.transition(
            ControlEvent.ENABLE_ACTIVE,
            neutral_pose=True,
            user_approved=True,
            advance_epoch=True,
        )
        if not res.accepted:
            self._dwell_consumed = False
            return ResumeSnapshot(
                status=ResumeStatus.READY_TO_RESUME,
                session_state=res.session.state,
                epoch=res.session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason=res.reason,
                guidance=_guidance_for_state(res.session.state),
            )
        self._log_event("resume_active", res.session.state, res.session.epoch, reason)
        return ResumeSnapshot(
            status=ResumeStatus.ACTIVE,
            session_state=res.session.state,
            epoch=res.session.epoch,
            dwell_progress=1.0,
            dwell_elapsed_s=elapsed_s,
            can_resume=False,
            resumed_this_step=True,
            gesture_rearmed=False,
            desktop_click_suppressed=True,
            reason=reason,
            guidance=ACTIVE_CONTROL_MESSAGE,
        )

    def confirm_manual_resume(
        self,
        *,
        neutral_pose: bool,
        pinch_active: bool,
        epoch: int | None = None,
    ) -> ResumeSnapshot:
        """Explicit internal Resume button action with the same safety guards."""
        session = self._sm.session
        if session.state is SessionState.STOPPED:
            self._reset_dwell()
            return ResumeSnapshot(
                status=ResumeStatus.STOPPED,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason="manual_restart_required",
                guidance=STOPPED_GUIDANCE_MESSAGE,
            )

        if epoch is not None and epoch != session.epoch:
            return ResumeSnapshot(
                status=ResumeStatus.READY_TO_RESUME if session.state is SessionState.READY else ResumeStatus.IDLE,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=self._gesture_rearmed,
                desktop_click_suppressed=True,
                reason="stale_epoch",
                guidance=_guidance_for_state(session.state),
            )

        if session.state is SessionState.ACTIVE:
            return ResumeSnapshot(
                status=ResumeStatus.ACTIVE,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=self._gesture_rearmed,
                desktop_click_suppressed=True,
                reason="already_active",
                guidance=ACTIVE_CONTROL_MESSAGE,
            )

        if session.state is not SessionState.READY:
            return ResumeSnapshot(
                status=ResumeStatus.LOST if session.state is SessionState.LOST else ResumeStatus.IDLE,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason="resume_requires_ready",
                guidance=_guidance_for_state(session.state),
            )

        blocker = self._release_blocker_reason()
        if blocker is not None:
            self._reset_dwell()
            return ResumeSnapshot(
                status=ResumeStatus.WAITING_NEUTRAL,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason=blocker,
                guidance="Desktop release incomplete — output stays disabled.",
            )

        if pinch_active:
            self._saw_pinch_during_recovery = True
            self._reset_dwell()
            return ResumeSnapshot(
                status=ResumeStatus.WAITING_NEUTRAL,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason="pinch_active_blocks_resume",
                guidance=WAITING_NEUTRAL_MESSAGE,
            )

        if not neutral_pose:
            self._reset_dwell()
            return ResumeSnapshot(
                status=ResumeStatus.WAITING_NEUTRAL,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason="neutral_pose_required",
                guidance=WAITING_NEUTRAL_MESSAGE,
            )

        return self._complete_reactivation(elapsed_s=0.0, reason="manual_resume")

    def update(
        self,
        *,
        in_resume_target: bool,
        neutral_pose: bool,
        pinch_active: bool,
        epoch: int,
        sequence: int,
        timestamp_s: float | None = None,
        lock_ready: bool | None = None,
        selected_hand: str | None = None,
    ) -> ResumeSnapshot:
        """Advance recovery and dwell state from one current-epoch observation."""
        now = float(self._clock()) if timestamp_s is None else float(timestamp_s)
        if not math.isfinite(now):
            self._reset_dwell()
            s = self._sm.session
            return ResumeSnapshot(
                status=ResumeStatus.IDLE,
                session_state=s.state,
                epoch=s.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason="invalid_timestamp",
                guidance=_guidance_for_state(s.state),
            )

        session = self._sm.session

        if session.state is SessionState.STOPPED:
            self._reset_dwell()
            self._gesture_rearmed = False
            self._log_event("stop_observed", session.state, session.epoch, "manual_restart_required")
            return ResumeSnapshot(
                status=ResumeStatus.STOPPED,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason="manual_restart_required",
                guidance=STOPPED_GUIDANCE_MESSAGE,
            )

        if epoch != session.epoch:
            return ResumeSnapshot(
                status=(
                    ResumeStatus.LOST
                    if session.state is SessionState.LOST
                    else ResumeStatus.READY_TO_RESUME
                    if session.state is SessionState.READY
                    else ResumeStatus.ACTIVE
                    if session.state is SessionState.ACTIVE
                    else ResumeStatus.IDLE
                ),
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=self._gesture_rearmed if session.state is SessionState.ACTIVE else False,
                desktop_click_suppressed=True,
                reason="stale_epoch",
                guidance=_guidance_for_state(session.state),
            )

        if self._last_sequence is not None and sequence <= self._last_sequence:
            return ResumeSnapshot(
                status=ResumeStatus.DWELLING if self._dwell_started_s is not None else ResumeStatus.READY_TO_RESUME
                if session.state is SessionState.READY
                else ResumeStatus.ACTIVE
                if session.state is SessionState.ACTIVE
                else ResumeStatus.LOST
                if session.state is SessionState.LOST
                else ResumeStatus.IDLE,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=(
                    min(1.0, max(0.0, (now - self._dwell_started_s) / self.dwell_s))
                    if self._dwell_started_s is not None
                    else 0.0
                ),
                dwell_elapsed_s=(
                    max(0.0, now - self._dwell_started_s)
                    if self._dwell_started_s is not None
                    else 0.0
                ),
                can_resume=session.state is SessionState.READY and neutral_pose and not pinch_active,
                resumed_this_step=False,
                gesture_rearmed=self._gesture_rearmed if session.state is SessionState.ACTIVE else False,
                desktop_click_suppressed=True,
                reason="stale_sequence",
                guidance=_guidance_for_state(session.state),
            )

        self._last_sequence = sequence

        if session.state is SessionState.LOST:
            self._reset_dwell()
            self._dwell_consumed = False
            self._gesture_rearmed = False
            if pinch_active:
                self._saw_pinch_during_recovery = True
            if lock_ready and selected_hand:
                res = self._sm.transition(
                    ControlEvent.LOCK_ACQUIRED,
                    epoch=epoch,
                    selected_hand=selected_hand,
                    sequence=sequence,
                )
                if res.accepted:
                    self._log_event("recovery_ready", res.session.state, res.session.epoch, res.reason)
                    return ResumeSnapshot(
                        status=ResumeStatus.WAITING_NEUTRAL
                        if (pinch_active or not neutral_pose)
                        else ResumeStatus.READY_TO_RESUME,
                        session_state=res.session.state,
                        epoch=res.session.epoch,
                        dwell_progress=0.0,
                        dwell_elapsed_s=0.0,
                        can_resume=not pinch_active and neutral_pose,
                        resumed_this_step=False,
                        gesture_rearmed=False,
                        desktop_click_suppressed=True,
                        reason="recovered_to_ready",
                        guidance=WAITING_NEUTRAL_MESSAGE if (pinch_active or not neutral_pose) else READY_RESUME_MESSAGE,
                    )
            return ResumeSnapshot(
                status=ResumeStatus.LOST,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason="tracking_lost",
                guidance=LOST_GUIDANCE_MESSAGE,
            )

        if session.state is SessionState.ACTIVE:
            if not in_resume_target:
                self._dwell_consumed = False
            if not self._gesture_rearmed:
                if pinch_active:
                    # A pinch already in progress on resume can NEVER click.
                    return ResumeSnapshot(
                        status=ResumeStatus.ACTIVE,
                        session_state=session.state,
                        epoch=session.epoch,
                        dwell_progress=0.0,
                        dwell_elapsed_s=0.0,
                        can_resume=False,
                        resumed_this_step=False,
                        gesture_rearmed=False,
                        desktop_click_suppressed=True,
                        reason="awaiting_pinch_release",
                        guidance=WAITING_NEUTRAL_MESSAGE,
                    )
                self._gesture_rearmed = True
                self._saw_pinch_during_recovery = False
                return ResumeSnapshot(
                    status=ResumeStatus.ACTIVE,
                    session_state=session.state,
                    epoch=session.epoch,
                    dwell_progress=0.0,
                    dwell_elapsed_s=0.0,
                    can_resume=False,
                    resumed_this_step=False,
                    gesture_rearmed=True,
                    desktop_click_suppressed=True,
                    reason="gestures_rearmed",
                    guidance=ACTIVE_CONTROL_MESSAGE,
                )
            return ResumeSnapshot(
                status=ResumeStatus.ACTIVE,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=True,
                desktop_click_suppressed=False,
                reason="active",
                guidance=ACTIVE_CONTROL_MESSAGE,
            )

        if session.state is not SessionState.READY:
            self._reset_dwell()
            self._gesture_rearmed = False
            return ResumeSnapshot(
                status=ResumeStatus.IDLE,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason=f"state_{session.state.value.lower()}",
                guidance=_guidance_for_state(session.state),
            )

        # READY state: enforce release ledger, neutral pose, no active pinch, and full dwell.
        blocker = self._release_blocker_reason()
        if blocker is not None:
            self._reset_dwell()
            return ResumeSnapshot(
                status=ResumeStatus.WAITING_NEUTRAL,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason=blocker,
                guidance="Desktop release incomplete — output stays disabled.",
            )

        if pinch_active:
            self._saw_pinch_during_recovery = True
            self._reset_dwell()
            return ResumeSnapshot(
                status=ResumeStatus.WAITING_NEUTRAL,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason="pinch_active_blocks_resume",
                guidance=WAITING_NEUTRAL_MESSAGE,
            )

        if not neutral_pose:
            self._reset_dwell()
            return ResumeSnapshot(
                status=ResumeStatus.WAITING_NEUTRAL,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason="neutral_pose_required",
                guidance=WAITING_NEUTRAL_MESSAGE,
            )

        if not in_resume_target:
            self._reset_dwell()
            self._dwell_consumed = False
            return ResumeSnapshot(
                status=ResumeStatus.READY_TO_RESUME,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=True,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason="outside_resume_target",
                guidance=READY_RESUME_MESSAGE,
            )

        if self._dwell_consumed:
            return ResumeSnapshot(
                status=ResumeStatus.READY_TO_RESUME,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=0.0,
                dwell_elapsed_s=0.0,
                can_resume=False,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason="resume_already_consumed",
                guidance=READY_RESUME_MESSAGE,
            )

        if self._dwell_started_s is None:
            self._dwell_started_s = now

        elapsed_s = max(0.0, now - self._dwell_started_s)
        progress = min(1.0, elapsed_s / self.dwell_s)
        if elapsed_s < self.dwell_s:
            return ResumeSnapshot(
                status=ResumeStatus.DWELLING,
                session_state=session.state,
                epoch=session.epoch,
                dwell_progress=progress,
                dwell_elapsed_s=elapsed_s,
                can_resume=True,
                resumed_this_step=False,
                gesture_rearmed=False,
                desktop_click_suppressed=True,
                reason="dwelling",
                guidance=f"Hold to resume… {int(round(progress * 100))}%",
            )

        return self._complete_reactivation(elapsed_s=elapsed_s, reason="dwell_resume")

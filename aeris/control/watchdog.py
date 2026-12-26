"""Independent frozen-camera watchdog (Phase 7 Part 7.3).

Design rationale:
- ``DEFAULT_WATCHDOG_TIMEOUT_S = 0.750`` is a starting hypothesis: for a
  typical 15-30 fps webcam (33-67 ms per frame), 750 ms tolerates brief
  scheduling hiccups while catching a stalled or disconnected feed in under
  one second. Tune this value from measured frame cadence on the target PC.
- Runs independently of camera capture and inference callbacks.
- Rejects old epochs, duplicate sequences, timestamp regressions, and delayed
  frames so UI refreshes or stale callbacks can never mask a frozen feed.
- Guarantees a single loss transition and owned-input cleanup callback on
  expiry without blocking on camera release.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from aeris.control.session import ControlEvent, ControlStateMachine, SessionState

DEFAULT_WATCHDOG_TIMEOUT_S = 0.750
DEFAULT_WATCHDOG_INTERVAL_S = 0.050


@dataclass(frozen=True)
class WatchdogCheckResult:
    """Result of a single independent watchdog evaluation."""

    expired: bool
    triggered_loss: bool
    age_s: float | None
    reason: str


class FrameWatchdog:
    """Monitors monotonic age of the latest valid current-epoch observation."""

    def __init__(
        self,
        state_machine: ControlStateMachine,
        timeout_s: float = DEFAULT_WATCHDOG_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
        on_loss: Callable[[str], None] | None = None,
    ) -> None:
        if timeout_s <= 0.0 or not math.isfinite(timeout_s):
            raise ValueError("timeout_s must be a positive finite number.")
        self._sm = state_machine
        self.timeout_s = float(timeout_s)
        self._clock = clock
        self._on_loss = on_loss
        self._lock = threading.Lock()

        self._armed = False
        self._armed_epoch: int | None = None
        self._armed_at_s: float | None = None
        self._last_valid_ts: float | None = None
        self._last_sequence: int | None = None
        self._loss_fired = False

    def arm(self, epoch: int | None = None) -> None:
        """Arm the watchdog for the active epoch starting from now."""
        with self._lock:
            self._armed = True
            self._armed_epoch = self._sm.session.epoch if epoch is None else epoch
            self._armed_at_s = float(self._clock())
            self._last_valid_ts = None
            self._last_sequence = None
            self._loss_fired = False

    def disarm(self) -> None:
        """Disarm cleanly (for example, when entering Paused or Stopped)."""
        with self._lock:
            self._armed = False
            self._armed_epoch = None
            self._armed_at_s = None
            self._last_valid_ts = None
            self._last_sequence = None
            self._loss_fired = False

    def record_valid_observation(
        self,
        epoch: int,
        sequence: int,
        timestamp_s: float | None = None,
    ) -> bool:
        """Record a valid current-epoch observation. Rejects stale/old/regressed data."""
        now = float(self._clock())
        obs_ts = now if timestamp_s is None else float(timestamp_s)
        if not math.isfinite(obs_ts):
            return False

        with self._lock:
            if not self._armed:
                return False
            if self._loss_fired:
                # Never auto-reset a triggered loss with a late callback.
                return False
            if epoch != self._sm.session.epoch or epoch != self._armed_epoch:
                return False
            if self._last_sequence is not None and sequence <= self._last_sequence:
                return False
            if self._last_valid_ts is not None and obs_ts < self._last_valid_ts:
                return False
            if (now - obs_ts) > self.timeout_s:
                return False

            self._last_sequence = sequence
            self._last_valid_ts = obs_ts
            return True

    def _fire_loss(self, reason: str, age_s: float | None) -> WatchdogCheckResult:
        res = self._sm.transition(ControlEvent.TRACKING_LOST)
        if self._on_loss is not None and (res.accepted or res.released_inputs):
            self._on_loss(reason)
        return WatchdogCheckResult(
            expired=True,
            triggered_loss=res.accepted,
            age_s=age_s,
            reason=reason,
        )

    def check(self) -> WatchdogCheckResult:
        """Evaluate frame age independently of capture/inference delivery."""
        now = float(self._clock())
        with self._lock:
            if not self._armed:
                return WatchdogCheckResult(False, False, None, "not_armed")
            if self._loss_fired:
                return WatchdogCheckResult(True, False, None, "already_lost")
            if self._sm.session.state not in (
                SessionState.SEARCHING,
                SessionState.READY,
                SessionState.ACTIVE,
            ):
                return WatchdogCheckResult(False, False, None, "inactive_state")

            ref = self._last_valid_ts if self._last_valid_ts is not None else self._armed_at_s
            if ref is None:
                return WatchdogCheckResult(False, False, None, "no_frame_yet")
            age_s = now - ref
            if age_s <= self.timeout_s:
                return WatchdogCheckResult(False, False, age_s, "ok")

            self._loss_fired = True

        # Trigger transition and cleanup outside lock so callbacks stay deadlock-free.
        return self._fire_loss("watchdog_timeout", age_s)

    def notify_disconnected(self) -> WatchdogCheckResult:
        """Immediately transition to Lost once when the camera reports disconnection."""
        with self._lock:
            if self._loss_fired:
                return WatchdogCheckResult(True, False, None, "already_lost")
            self._loss_fired = True
        return self._fire_loss("camera_disconnected", None)


class WatchdogTimer:
    """Background daemon timer checking FrameWatchdog independently of camera threads."""

    def __init__(
        self,
        watchdog: FrameWatchdog,
        interval_s: float = DEFAULT_WATCHDOG_INTERVAL_S,
    ) -> None:
        self._watchdog = watchdog
        self._interval_s = max(0.005, float(interval_s))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="aeris-frame-watchdog",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout_s: float = 1.0) -> bool:
        self._stop_event.set()
        if self._thread is None:
            return True
        self._thread.join(timeout=max(0.0, timeout_s))
        alive = self._thread.is_alive()
        if not alive:
            self._thread = None
        return not alive

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._watchdog.check()
            self._stop_event.wait(self._interval_s)

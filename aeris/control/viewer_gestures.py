"""Single-hand 3D viewer Rotate/Move gesture controller (Phase 13 Part 13.3).

Design rules:
- Pure standard-library module (zero Qt, OpenCV, OS-input, or slide imports).
- Scoped strictly to ``SessionMode.VIEWER_3D`` and ``SessionState.ACTIVE`` with
  a valid lock and matching session epoch.
- Stores anchor hand position and starting object transform **at pinch entry**
  so there is zero drift across held frames and zero jump on a new lock.
- Maps horizontal/vertical movement to bounded relative rotation angles
  (``rotate`` mode) or screen-plane translation (``move`` mode).
- Release freezes transform. Tool change, lock loss, wrong mode, epoch change,
  or Stop immediately clears the gesture and requires a fresh pinch entry.
- Never dispatches desktop pointer moves or slide navigation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from aeris.control.session import SessionMode, SessionState

INITIAL_ROT_X = -0.45
INITIAL_ROT_Y = 0.60
INITIAL_PAN_X = 0.0
INITIAL_PAN_Y = 0.0
INITIAL_ZOOM = 1.0

MIN_ROT_X = -1.5
MAX_ROT_X = 1.5
MAX_PAN = 2.5
MIN_ZOOM = 0.4
MAX_ZOOM = 3.0

DEFAULT_ROTATE_SENSITIVITY = 2.5
DEFAULT_MOVE_SENSITIVITY = 2.0


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


@dataclass(frozen=True)
class TransformPose:
    """Pure relative UI 3D transform snapshot (not physical depth)."""

    rot_x: float = INITIAL_ROT_X
    rot_y: float = INITIAL_ROT_Y
    pan_x: float = INITIAL_PAN_X
    pan_y: float = INITIAL_PAN_Y
    zoom: float = INITIAL_ZOOM


@dataclass(frozen=True)
class ViewerGestureResult:
    """Result of processing one source frame for single-hand 3D control."""

    active: bool
    emitted: bool
    pose: TransformPose
    command: dict[str, object] | None
    reason: str
    dispatches_desktop_pointer: bool = False
    changes_slides: bool = False


class OneHandViewerController:
    """Maps one pinched hand's relative motion to Rotate or Move transforms."""

    def __init__(
        self,
        *,
        tool: str = "rotate",
        rotate_sensitivity: float = DEFAULT_ROTATE_SENSITIVITY,
        move_sensitivity: float = DEFAULT_MOVE_SENSITIVITY,
    ) -> None:
        if tool not in ("rotate", "move", "zoom"):
            raise ValueError(f"Unsupported viewer tool: {tool!r}")
        if rotate_sensitivity <= 0.0 or not math.isfinite(rotate_sensitivity):
            raise ValueError("rotate_sensitivity must be finite and > 0.")
        if move_sensitivity <= 0.0 or not math.isfinite(move_sensitivity):
            raise ValueError("move_sensitivity must be finite and > 0.")

        self.tool = tool
        self.rotate_sensitivity = float(rotate_sensitivity)
        self.move_sensitivity = float(move_sensitivity)
        self.pose = TransformPose()

        self._active_epoch: int | None = None
        self._dragging = False
        self._anchor_xy: tuple[float, float] | None = None
        self._anchor_pose: TransformPose | None = None
        self._require_open_release = False
        self._prev_pinch = False

    def _clear_drag(self, *, require_open: bool = False) -> None:
        self._dragging = False
        self._anchor_xy = None
        self._anchor_pose = None
        if require_open:
            self._require_open_release = True

    def set_tool(self, tool: str) -> None:
        if tool not in ("rotate", "move", "zoom"):
            raise ValueError(f"Unsupported viewer tool: {tool!r}")
        if tool != self.tool:
            self.tool = tool
            self._clear_drag(require_open=self._prev_pinch)

    def stop(self) -> ViewerGestureResult:
        """Immediately clear gesture without altering the frozen pose."""
        self._clear_drag(require_open=True)
        return ViewerGestureResult(False, False, self.pose, None, "stopped", False, False)

    def reset_view(self) -> ViewerGestureResult:
        """Clear gesture and emit exact reset command to starting view."""
        self._clear_drag(require_open=self._prev_pinch)
        self.pose = TransformPose()
        return ViewerGestureResult(
            False,
            True,
            self.pose,
            {"action": "reset"},
            "reset",
            False,
            False,
        )

    def _make_command(self) -> dict[str, object]:
        return {
            "action": "set_transform",
            "tool": self.tool,
            "rot_x": self.pose.rot_x,
            "rot_y": self.pose.rot_y,
            "pan_x": self.pose.pan_x,
            "pan_y": self.pose.pan_y,
            "zoom": self.pose.zoom,
        }

    def step(
        self,
        *,
        pointer_xy: tuple[float, float] | None,
        pinch_active: bool,
        epoch: int,
        session_state: SessionState,
        mode: SessionMode,
        lock_valid: bool,
        tool: str | None = None,
    ) -> ViewerGestureResult:
        """Advance single-hand Rotate/Move state for one frame."""
        if tool is not None:
            self.set_tool(tool)

        if self._active_epoch is None:
            self._active_epoch = epoch
        elif epoch != self._active_epoch:
            self._active_epoch = epoch
            self._prev_pinch = pinch_active
            self._clear_drag(require_open=pinch_active)
            return ViewerGestureResult(
                False, False, self.pose, None, "epoch_changed", False, False
            )

        if session_state is not SessionState.ACTIVE or not lock_valid:
            self._prev_pinch = pinch_active
            self._clear_drag(require_open=pinch_active)
            return ViewerGestureResult(
                False, False, self.pose, None, "session_inactive_or_unlocked", False, False
            )

        if mode is not SessionMode.VIEWER_3D:
            self._prev_pinch = pinch_active
            self._clear_drag(require_open=pinch_active)
            return ViewerGestureResult(
                False, False, self.pose, None, "wrong_mode", False, False
            )

        if (
            pointer_xy is None
            or len(pointer_xy) != 2
            or not (math.isfinite(pointer_xy[0]) and math.isfinite(pointer_xy[1]))
        ):
            self._prev_pinch = pinch_active
            self._clear_drag(require_open=pinch_active)
            return ViewerGestureResult(
                False, False, self.pose, None, "invalid_pointer", False, False
            )

        px, py = float(pointer_xy[0]), float(pointer_xy[1])
        pinch_entered = pinch_active and not self._prev_pinch
        self._prev_pinch = pinch_active

        if not pinch_active:
            self._require_open_release = False
            was_dragging = self._dragging
            self._clear_drag(require_open=False)
            return ViewerGestureResult(
                False,
                False,
                self.pose,
                None,
                "released" if was_dragging else "idle",
                False,
                False,
            )

        if self._require_open_release:
            return ViewerGestureResult(
                False, False, self.pose, None, "awaiting_open_release", False, False
            )

        if self.tool not in ("rotate", "move"):
            return ViewerGestureResult(
                False, False, self.pose, None, "tool_not_single_hand_drag", False, False
            )

        if pinch_entered or not self._dragging:
            # Capture starting hand anchor and object transform at pinch entry.
            self._dragging = True
            self._anchor_xy = (px, py)
            self._anchor_pose = self.pose
            return ViewerGestureResult(
                True, False, self.pose, None, "anchor_captured", False, False
            )

        assert self._anchor_xy is not None and self._anchor_pose is not None
        dx = px - self._anchor_xy[0]
        dy = py - self._anchor_xy[1]

        if self.tool == "rotate":
            rot_y = self._anchor_pose.rot_y + dx * self.rotate_sensitivity
            rot_x = _clamp(
                self._anchor_pose.rot_x + dy * self.rotate_sensitivity,
                MIN_ROT_X,
                MAX_ROT_X,
            )
            self.pose = replace(self._anchor_pose, rot_x=rot_x, rot_y=rot_y)
        else:  # move
            pan_x = _clamp(
                self._anchor_pose.pan_x + dx * self.move_sensitivity,
                -MAX_PAN,
                MAX_PAN,
            )
            pan_y = _clamp(
                self._anchor_pose.pan_y - dy * self.move_sensitivity,
                -MAX_PAN,
                MAX_PAN,
            )
            self.pose = replace(self._anchor_pose, pan_x=pan_x, pan_y=pan_y)

        return ViewerGestureResult(
            True,
            True,
            self.pose,
            self._make_command(),
            f"{self.tool}_updated",
            False,
            False,
        )

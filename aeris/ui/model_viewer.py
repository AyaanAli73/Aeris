"""Offline 3D cube viewer with narrow message validation (Phase 13 Part 13.2).

Design rules:
- Loads **local offline assets only** (``aeris/viewer/scene.html`` + ``scene.js``);
  zero CDN links, zero external HTTP requests, strict CSP in ``scene.html``.
- Exposes a narrow structured command bridge (``set_tool``, ``transform``,
  ``reset``, ``resize``) with strict finite-number & allowlist validation.
  Rejects unknown actions, extra keys, booleans, ``NaN``/``Inf``, and never
  exposes filesystem or arbitrary script execution to page scripts.
- Includes a self-contained ``FallbackCubeWidget`` (QPainter software 3D cube)
  so the UI and offscreen tests always remain functional even when WebEngine
  is unavailable or disabled.
- 3D rotate, move, and zoom are **relative UI transformations**, not physical
  depth measurements.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from aeris.ui.theme import COLOR_STATE_PAUSED, build_stylesheet


class ViewerTool(str, Enum):
    """Allowlisted single-hand 3D viewer tools."""

    ROTATE = "rotate"
    MOVE = "move"
    ZOOM = "zoom"


ALLOWED_VIEWER_ACTIONS: frozenset[str] = frozenset({"set_tool", "transform", "set_transform", "reset", "resize"})
ALLOWED_KEYS_BY_ACTION: dict[str, frozenset[str]] = {
    "set_tool": frozenset({"action", "tool"}),
    "transform": frozenset({"action", "tool", "dx", "dy", "scale_delta"}),
    "set_transform": frozenset({"action", "tool", "rot_x", "rot_y", "pan_x", "pan_y", "zoom"}),
    "reset": frozenset({"action"}),
    "resize": frozenset({"action", "width", "height"}),
}

MIN_ZOOM = 0.4
MAX_ZOOM = 3.0
MAX_PAN = 2.5


@dataclass(frozen=True)
class ViewerState:
    """Deterministic relative UI view state of the 3D cube scene."""

    tool: ViewerTool = ViewerTool.ROTATE
    rot_x: float = -0.45
    rot_y: float = 0.60
    pan_x: float = 0.0
    pan_y: float = 0.0
    zoom: float = 1.0
    width: int = 640
    height: int = 400


INITIAL_VIEWER_STATE = ViewerState()


@dataclass(frozen=True)
class ValidatedViewerCommand:
    """Validated narrow message safe to forward to the 3D scene."""

    ok: bool
    reason: str
    payload: dict[str, Any] | None = None


def resolve_viewer_dir(base_dir: Path | None = None) -> Path:
    """Resolve ``aeris/viewer`` independently of cwd (and frozen builds)."""
    if base_dir is not None:
        return Path(base_dir).resolve()
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS")) / "aeris" / "viewer"
    return Path(__file__).resolve().parent.parent / "viewer"


def _is_finite_real(val: object) -> bool:
    return (
        val is not None
        and not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
    )


def validate_viewer_command(raw: object) -> ValidatedViewerCommand:
    """Strictly validate a structured viewer message (no arbitrary JS/keys)."""
    if not isinstance(raw, dict):
        return ValidatedViewerCommand(False, "invalid_payload_type")

    action = raw.get("action")
    if not isinstance(action, str) or action not in ALLOWED_VIEWER_ACTIONS:
        return ValidatedViewerCommand(False, "unknown_action")

    extra = set(raw.keys()) - ALLOWED_KEYS_BY_ACTION[action]
    if extra:
        return ValidatedViewerCommand(False, "unexpected_keys")

    if action == "reset":
        return ValidatedViewerCommand(True, "ok", {"action": "reset"})

    if action == "set_tool":
        tool_raw = raw.get("tool")
        if not isinstance(tool_raw, str):
            return ValidatedViewerCommand(False, "unknown_tool")
        try:
            tool = ViewerTool(tool_raw)
        except ValueError:
            return ValidatedViewerCommand(False, "unknown_tool")
        return ValidatedViewerCommand(True, "ok", {"action": "set_tool", "tool": tool.value})

    if action == "resize":
        w = raw.get("width")
        h = raw.get("height")
        if not (_is_finite_real(w) and _is_finite_real(h)) or float(w) <= 0 or float(h) <= 0:  # type: ignore[arg-type]
            return ValidatedViewerCommand(False, "invalid_dimensions")
        return ValidatedViewerCommand(
            True, "ok", {"action": "resize", "width": int(round(float(w))), "height": int(round(float(h)))}  # type: ignore[arg-type]
        )

    if action == "set_transform":
        vals = (
            raw.get("rot_x"),
            raw.get("rot_y"),
            raw.get("pan_x"),
            raw.get("pan_y"),
            raw.get("zoom"),
        )
        if not all(_is_finite_real(v) for v in vals):
            return ValidatedViewerCommand(False, "non_finite_value")
        payload = {
            "action": "set_transform",
            "rot_x": float(vals[0]),  # type: ignore[arg-type]
            "rot_y": float(vals[1]),  # type: ignore[arg-type]
            "pan_x": float(vals[2]),  # type: ignore[arg-type]
            "pan_y": float(vals[3]),  # type: ignore[arg-type]
            "zoom": float(vals[4]),  # type: ignore[arg-type]
        }
        if "tool" in raw:
            tool_raw = raw["tool"]
            if not isinstance(tool_raw, str):
                return ValidatedViewerCommand(False, "unknown_tool")
            try:
                payload["tool"] = ViewerTool(tool_raw).value
            except ValueError:
                return ValidatedViewerCommand(False, "unknown_tool")
        return ValidatedViewerCommand(True, "ok", payload)

    # action == "transform"
    dx = raw.get("dx", 0.0)
    dy = raw.get("dy", 0.0)
    sd = raw.get("scale_delta", 0.0)
    if not (_is_finite_real(dx) and _is_finite_real(dy) and _is_finite_real(sd)):
        return ValidatedViewerCommand(False, "non_finite_value")

    payload: dict[str, Any] = {
        "action": "transform",
        "dx": float(dx),  # type: ignore[arg-type]
        "dy": float(dy),  # type: ignore[arg-type]
        "scale_delta": float(sd),  # type: ignore[arg-type]
    }
    if "tool" in raw:
        tool_raw = raw["tool"]
        if not isinstance(tool_raw, str):
            return ValidatedViewerCommand(False, "unknown_tool")
        try:
            payload["tool"] = ViewerTool(tool_raw).value
        except ValueError:
            return ValidatedViewerCommand(False, "unknown_tool")
    return ValidatedViewerCommand(True, "ok", payload)


def apply_viewer_command(
    state: ViewerState,
    raw: object,
) -> tuple[ViewerState, ValidatedViewerCommand]:
    """Validate and apply one message deterministically to ``ViewerState``."""
    check = validate_viewer_command(raw)
    if not check.ok or check.payload is None:
        return state, check

    p = check.payload
    action = p["action"]
    if action == "reset":
        return (
            replace(INITIAL_VIEWER_STATE, width=state.width, height=state.height),
            check,
        )
    if action == "set_tool":
        return replace(state, tool=ViewerTool(p["tool"])), check
    if action == "resize":
        return (
            replace(
                state,
                width=max(64, int(p["width"])),
                height=max(64, int(p["height"])),
            ),
            check,
        )

    if action == "set_transform":
        tool = ViewerTool(p["tool"]) if "tool" in p else state.tool
        return (
            replace(
                state,
                tool=tool,
                rot_x=max(-1.5, min(1.5, float(p["rot_x"]))),
                rot_y=float(p["rot_y"]),
                pan_x=max(-MAX_PAN, min(MAX_PAN, float(p["pan_x"]))),
                pan_y=max(-MAX_PAN, min(MAX_PAN, float(p["pan_y"]))),
                zoom=max(MIN_ZOOM, min(MAX_ZOOM, float(p["zoom"]))),
            ),
            check,
        )

    tool = ViewerTool(p["tool"]) if "tool" in p else state.tool
    dx = float(p["dx"])
    dy = float(p["dy"])
    sd = float(p["scale_delta"])
    if tool is ViewerTool.ROTATE:
        rot_y = state.rot_y + dx * 2.5
        rot_x = max(-1.5, min(1.5, state.rot_x + dy * 2.5))
        return replace(state, tool=tool, rot_x=rot_x, rot_y=rot_y), check
    if tool is ViewerTool.MOVE:
        pan_x = max(-MAX_PAN, min(MAX_PAN, state.pan_x + dx * 2.0))
        pan_y = max(-MAX_PAN, min(MAX_PAN, state.pan_y - dy * 2.0))
        return replace(state, tool=tool, pan_x=pan_x, pan_y=pan_y), check
    # ZOOM
    delta_z = sd if sd != 0.0 else (-dy * 1.5)
    zoom = max(MIN_ZOOM, min(MAX_ZOOM, state.zoom + delta_z))
    return replace(state, tool=tool, zoom=zoom), check


_CUBE_VERTS: tuple[tuple[float, float, float], ...] = (
    (-1.0, -1.0, -1.0), (1.0, -1.0, -1.0), (1.0, 1.0, -1.0), (-1.0, 1.0, -1.0),
    (-1.0, -1.0,  1.0), (1.0, -1.0,  1.0), (1.0, 1.0,  1.0), (-1.0, 1.0,  1.0),
)
_CUBE_FACES: tuple[tuple[tuple[int, int, int, int], str], ...] = (
    ((0, 1, 2, 3), "#0f766e"),
    ((4, 5, 6, 7), "#14b8a6"),
    ((0, 1, 5, 4), "#0284c7"),
    ((3, 2, 6, 7), "#38bdf8"),
    ((0, 3, 7, 4), "#334155"),
    ((1, 2, 6, 5), "#475569"),
)


class FallbackCubeWidget(QWidget):
    """Zero-WebEngine QPainter fallback rendering the same 3D cube offline."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = INITIAL_VIEWER_STATE
        self.setMinimumSize(320, 220)

    def set_state(self, state: ViewerState) -> None:
        self._state = state
        self.update()

    def _project(self, v: tuple[float, float, float]) -> tuple[float, float, float]:
        cx, sx = math.cos(self._state.rot_x), math.sin(self._state.rot_x)
        cy, sy = math.cos(self._state.rot_y), math.sin(self._state.rot_y)
        x1 = v[0] * cy + v[2] * sy
        z1 = -v[0] * sy + v[2] * cy
        y2 = v[1] * cx - z1 * sx
        z2 = v[1] * sx + z1 * cx
        dist = 4.6
        persp = dist / max(0.8, dist - z2)
        w = max(1, self.width())
        h = max(1, self.height())
        scale = min(w, h) * 0.24 * self._state.zoom
        return (
            w * 0.5 + (x1 + self._state.pan_x) * scale * persp,
            h * 0.5 - (y2 + self._state.pan_y) * scale * persp,
            z2,
        )

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#0b1220"))
        pts = [self._project(v) for v in _CUBE_VERTS]
        sorted_faces = sorted(
            _CUBE_FACES,
            key=lambda item: sum(pts[i][2] for i in item[0]) / 4.0,
        )
        pen = QPen(QColor("#e2e8f0"), 1.4)
        painter.setPen(pen)
        for idx, color in sorted_faces:
            poly = QPolygonF([QPointF(pts[i][0], pts[i][1]) for i in idx])
            painter.setBrush(QColor(color))
            painter.drawPolygon(poly)
        painter.end()


class ModelViewerPanel(QFrame):
    """Offline 3D cube viewer with Rotate/Move/Zoom/Reset & narrow bridge."""

    command_applied = Signal(dict)

    def __init__(
        self,
        *,
        use_webengine: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = INITIAL_VIEWER_STATE
        self._web_view: Any | None = None
        self._fallback: FallbackCubeWidget | None = None
        self.backend_kind = "fallback_qpainter"
        self._two_hand_controller: Any | None = None
        self.viewer_dir = resolve_viewer_dir()

        self.setObjectName("PageCard")
        self.setAccessibleName("AERIS Offline 3D Model Viewer")
        self.setStyleSheet(build_stylesheet())
        self._build_ui(use_webengine=use_webengine)
        self._refresh_hud()

    def _build_ui(self, *, use_webengine: bool) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("3D Model Viewer (Offline Relative View)", self)
        title.setObjectName("PreviewTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.status_label = QLabel("", self)
        self.status_label.setObjectName("CameraBadge")
        header.addWidget(self.status_label)
        outer.addLayout(header)

        # Toolbar: Rotate, Move, Zoom, Reset.
        tools = QHBoxLayout()
        tools.setSpacing(8)
        self.rotate_btn = QPushButton("Rotate", self)
        self.move_btn = QPushButton("Move", self)
        self.zoom_btn = QPushButton("Zoom", self)
        self.reset_btn = QPushButton("Reset", self)
        self.stop_btn = QPushButton("Stop", self)
        self.rearm_two_hand_btn = QPushButton("Rearm 2-Hand", self)
        for btn, acc, cb in (
            (self.rotate_btn, "Select Rotate 3D tool", lambda: self.send_command({"action": "set_tool", "tool": "rotate"})),
            (self.move_btn, "Select Move 3D tool", lambda: self.send_command({"action": "set_tool", "tool": "move"})),
            (self.zoom_btn, "Select Zoom 3D tool", lambda: self.send_command({"action": "set_tool", "tool": "zoom"})),
            (self.reset_btn, "Reset 3D model to starting view", self.reset_view),
            (self.rearm_two_hand_btn, "Deliberately rearm two-hand zoom baseline", self.rearm_two_hand_zoom),
            (self.stop_btn, "Stop 3D gesture control and freeze view", self.stop_viewer_control),
        ):
            if btn is self.stop_btn:
                btn.setObjectName("StopButton")
            elif btn is self.reset_btn:
                btn.setObjectName("PrimaryButton")
            else:
                btn.setObjectName("SecondaryButton")
            btn.setAccessibleName(acc)
            btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            btn.clicked.connect(cb)
            tools.addWidget(btn)
        tools.addStretch(1)
        outer.addLayout(tools)

        # Large one-hand zoom slider (Part 13.5 accessibility & recovery).
        zoom_row = QHBoxLayout()
        zoom_row.setSpacing(10)
        zoom_title = QLabel("One-Hand Zoom:", self)
        zoom_row.addWidget(zoom_title)
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.zoom_slider.setRange(int(round(MIN_ZOOM * 100)), int(round(MAX_ZOOM * 100)))
        self.zoom_slider.setValue(int(round(INITIAL_VIEWER_STATE.zoom * 100)))
        self.zoom_slider.setMinimumHeight(32)
        self.zoom_slider.setAccessibleName("One-hand 3D zoom slider")
        self.zoom_slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.zoom_slider.valueChanged.connect(self._on_zoom_slider_changed)
        zoom_row.addWidget(self.zoom_slider, 1)
        self.zoom_label = QLabel("1.00x", self)
        self.zoom_label.setMinimumWidth(48)
        zoom_row.addWidget(self.zoom_label)
        outer.addLayout(zoom_row)

        # Optional QtWebEngine stage loading strictly local scene.html.
        scene_html = self.viewer_dir / "scene.html"
        if use_webengine and scene_html.is_file():
            try:
                from PySide6.QtWebEngineWidgets import QWebEngineView

                view = QWebEngineView(self)
                view.load(QUrl.fromLocalFile(str(scene_html)))
                view.setMinimumSize(320, 220)
                outer.addWidget(view, 1)
                self._web_view = view
                self.backend_kind = "qt_webengine"
            except Exception:
                self._web_view = None

        if self._web_view is None:
            fb = FallbackCubeWidget(self)
            fb.set_state(self._state)
            outer.addWidget(fb, 1)
            self._fallback = fb
            self.backend_kind = "fallback_qpainter"

        self.note_label = QLabel(
            f"Backend: {self.backend_kind} | Relative motion drives the model — "
            "the camera does not measure exact physical depth.",
            self,
        )
        self.note_label.setObjectName("MutedNote")
        self.note_label.setStyleSheet(f"color: {COLOR_STATE_PAUSED};")
        self.note_label.setWordWrap(True)
        outer.addWidget(self.note_label)

    def current_state(self) -> ViewerState:
        return self._state

    def _sync_zoom_slider(self, zoom: float) -> None:
        clamped = max(MIN_ZOOM, min(MAX_ZOOM, float(zoom)))
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(int(round(clamped * 100)))
        self.zoom_slider.blockSignals(False)
        self.zoom_label.setText(f"{clamped:.2f}x")

    def _on_zoom_slider_changed(self, pct: int) -> None:
        target_zoom = max(MIN_ZOOM, min(MAX_ZOOM, pct / 100.0))
        self.send_command(
            {
                "action": "set_transform",
                "tool": "zoom",
                "rot_x": self._state.rot_x,
                "rot_y": self._state.rot_y,
                "pan_x": self._state.pan_x,
                "pan_y": self._state.pan_y,
                "zoom": target_zoom,
            }
        )
        self.zoom_label.setText(f"{self._state.zoom:.2f}x")
        if self._two_hand_controller is not None:
            self._two_hand_controller.set_zoom(self._state.zoom)

    def _refresh_hud(self) -> None:
        self.status_label.setText(
            f"Tool: {self._state.tool.value} | Zoom: {self._state.zoom:.2f}x"
        )
        if hasattr(self, "zoom_slider"):
            self._sync_zoom_slider(self._state.zoom)

    def attach_two_hand_controller(self, controller: Any | None) -> None:
        self._two_hand_controller = controller

    def stop_viewer_control(self) -> None:
        if self._two_hand_controller is not None:
            self._two_hand_controller.deactivate()
        self.note_label.setText("3D control stopped — model frozen at current view.")

    def rearm_two_hand_zoom(self) -> None:
        if self._two_hand_controller is not None:
            self._two_hand_controller.rearm()
        self.note_label.setText("Two-hand zoom rearmed — establish fresh pair distance.")

    def apply_two_hand_result(self, result: Any) -> None:
        """Apply a TwoHandZoomResult strictly freezing view on any loss/ambiguity."""
        if not result.emitted:
            if result.reason in (
                "marker_id_7_missing",
                "marker_id_23_missing",
                "duplicate_marker_id_7",
                "duplicate_marker_id_23",
                "same_wrist_for_both_markers",
                "marker_id_swap_detected",
                "frozen_awaiting_rearm",
            ):
                self.note_label.setText(
                    f"Zoom frozen ({result.reason}) — rearm two-hand or use one-hand slider."
                )
            return
        self.send_command(
            {
                "action": "set_transform",
                "tool": "zoom",
                "rot_x": self._state.rot_x,
                "rot_y": self._state.rot_y,
                "pan_x": self._state.pan_x,
                "pan_y": self._state.pan_y,
                "zoom": float(result.zoom),
            }
        )

    def send_command(self, raw: object) -> ValidatedViewerCommand:
        next_state, check = apply_viewer_command(self._state, raw)
        if not check.ok or check.payload is None:
            self.note_label.setText(f"Rejected viewer message: {check.reason}")
            return check

        self._state = next_state
        if self._fallback is not None:
            self._fallback.set_state(self._state)
        if self._web_view is not None:
            # Strict JSON-serialized payload sent only to allowlisted function.
            encoded = json.dumps(check.payload, allow_nan=False)
            self._web_view.page().runJavaScript(f"window.aerisApplyCommand({encoded});")

        self._refresh_hud()
        self.command_applied.emit(dict(check.payload))
        return check

    def reset_view(self) -> ValidatedViewerCommand:
        if self._two_hand_controller is not None:
            self._two_hand_controller.set_zoom(INITIAL_VIEWER_STATE.zoom)
        self.note_label.setText(
            f"Backend: {self.backend_kind} | Relative motion drives the model — "
            "the camera does not measure exact physical depth."
        )
        return self.send_command({"action": "reset"})

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self.send_command(
            {"action": "resize", "width": max(64, self.width()), "height": max(64, self.height())}
        )

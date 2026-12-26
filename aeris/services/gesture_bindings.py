"""Allowlisted custom gesture binding registry (Phase 12 Part 12.1).

Design rules:
- Pure standard-library module (no Qt, OpenCV, scikit-learn, shell, or OS input).
- Explicit small allowlist of safe local actions with stable IDs; rejects
  arbitrary scripts, shell strings, and keyboard macros.
- Protects reserved safety commands (``Pause``, ``Stop``, ``Emergency Stop``,
  ``Resume``, ``Ctrl+Alt+F10``) from reassignment.
- Rejects duplicate names and duplicate ``(mode, action_id)`` bindings with a
  clear warning unless explicit replacement confirmation is provided.
- Proposed bindings stay **disabled** until independent validation & user
  acceptance. Training/editor mode can never execute actions.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from aeris.control.pose_features import FEATURE_DIM, FEATURE_SCHEMA_VERSION
from aeris.control.session import SessionMode, SessionState

CUSTOM_BUNDLE_SCHEMA = "aeris_custom_bundle_v1"


@dataclass(frozen=True)
class AllowedAction:
    """One safe local action allowed for custom static-pose bindings."""

    action_id: str
    label: str
    allowed_modes: frozenset[SessionMode]


SUPPORTED_ACTIONS: dict[str, AllowedAction] = {
    "open_canvas": AllowedAction(
        "open_canvas",
        "Open Air Canvas",
        frozenset({SessionMode.PRACTICE, SessionMode.SLIDES, SessionMode.DRAW}),
    ),
    "next_slide": AllowedAction(
        "next_slide",
        "Next Slide",
        frozenset({SessionMode.SLIDES}),
    ),
    "prev_slide": AllowedAction(
        "prev_slide",
        "Previous Slide",
        frozenset({SessionMode.SLIDES}),
    ),
    "toggle_pointer": AllowedAction(
        "toggle_pointer",
        "Toggle Pointer Dot",
        frozenset({SessionMode.SLIDES, SessionMode.DRAW}),
    ),
    "undo_last": AllowedAction(
        "undo_last",
        "Undo Last Edit",
        frozenset({SessionMode.DRAW, SessionMode.KEYBOARD}),
    ),
}

RESERVED_ACTION_IDS: frozenset[str] = frozenset(
    {
        "pause",
        "stop",
        "emergency_stop",
        "resume",
        "disable_watchdog",
        "toggle_desktop",
    }
)

RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "pause",
        "stop",
        "emergency stop",
        "open palm pause",
        "resume",
        "ctrl+alt+f10",
        "ctrl+alt+f12",
        "ctrl+shift+f12",
    }
)


@dataclass(frozen=True)
class GestureBinding:
    """Immutable custom gesture binding definition."""

    binding_id: str
    name: str
    mode: SessionMode
    action_id: str
    enabled: bool = False
    sample_count: int = 0
    validated: bool = False


@dataclass(frozen=True)
class BindingOutcome:
    """Result of creating, updating, or toggling a custom gesture binding."""

    ok: bool
    binding: GestureBinding | None
    reason: str
    warning: str = ""


def actions_for_mode(mode: SessionMode) -> tuple[AllowedAction, ...]:
    return tuple(a for a in SUPPORTED_ACTIONS.values() if mode in a.allowed_modes)


class GestureBindingRegistry:
    """Manages allowlisted custom bindings with collision & safety-command guards."""

    def __init__(self) -> None:
        self._bindings: dict[str, GestureBinding] = {}
        self._counter = 0
        self.training_mode = True

    def can_execute_actions(self) -> bool:
        """Editing/training mode must never execute actions."""
        return not self.training_mode

    def list_bindings(self) -> tuple[GestureBinding, ...]:
        return tuple(self._bindings.values())

    def get(self, binding_id: str) -> GestureBinding | None:
        return self._bindings.get(binding_id)

    def add_binding(
        self,
        name: str,
        mode: SessionMode,
        action_id: str,
        *,
        confirm_replace: bool = False,
    ) -> BindingOutcome:
        clean_name = name.strip()
        if not clean_name:
            return BindingOutcome(False, None, "empty_name", "Enter a gesture name first.")

        name_key = clean_name.lower()
        act_key = action_id.strip().lower()

        # Protect reserved safety names, shortcuts, and actions.
        if name_key in RESERVED_NAMES or act_key in RESERVED_ACTION_IDS:
            return BindingOutcome(
                False,
                None,
                "reserved_safety_command",
                f"'{clean_name}' / '{action_id}' is reserved for Pause, Stop, or Emergency Stop.",
            )

        action = SUPPORTED_ACTIONS.get(act_key)
        if action is None:
            return BindingOutcome(
                False,
                None,
                "illegal_action",
                f"Action '{action_id}' is not in the allowlisted local action registry.",
            )

        if mode not in action.allowed_modes:
            return BindingOutcome(
                False,
                None,
                "action_not_allowed_in_mode",
                f"'{action.label}' is not allowed in {mode.value} mode.",
            )

        # Duplicate name check (case-insensitive).
        for existing in self._bindings.values():
            if existing.name.lower() == name_key:
                return BindingOutcome(
                    False,
                    None,
                    "duplicate_name",
                    f"Duplicate warning: gesture name '{clean_name}' already exists.",
                )

        # Duplicate (mode, action_id) collision check.
        collision_id: str | None = None
        for bid, existing in self._bindings.items():
            if existing.mode is mode and existing.action_id == act_key:
                collision_id = bid
                break

        if collision_id is not None:
            if not confirm_replace:
                existing = self._bindings[collision_id]
                return BindingOutcome(
                    False,
                    existing,
                    "duplicate_binding",
                    f"Duplicate warning: '{action.label}' is already bound in {mode.value} mode to '{existing.name}'. Confirm replacement to overwrite.",
                )
            del self._bindings[collision_id]

        self._counter += 1
        bid = f"bind-{self._counter}"
        # New proposed bindings ALWAYS start disabled until independently validated.
        binding = GestureBinding(
            binding_id=bid,
            name=clean_name,
            mode=mode,
            action_id=act_key,
            enabled=False,
            sample_count=0,
            validated=False,
        )
        self._bindings[bid] = binding
        return BindingOutcome(True, binding, "created", "")

    def mark_validated(self, binding_id: str, sample_count: int) -> BindingOutcome:
        existing = self._bindings.get(binding_id)
        if existing is None:
            return BindingOutcome(False, None, "not_found", "Gesture binding not found.")
        updated = replace(existing, sample_count=max(0, int(sample_count)), validated=True)
        self._bindings[binding_id] = updated
        return BindingOutcome(True, updated, "validated", "")

    def set_enabled(self, binding_id: str, enabled: bool) -> BindingOutcome:
        existing = self._bindings.get(binding_id)
        if existing is None:
            return BindingOutcome(False, None, "not_found", "Gesture binding not found.")
        if enabled and not existing.validated:
            return BindingOutcome(
                False,
                existing,
                "validation_required",
                "Keep disabled until independent validation and user acceptance pass.",
            )
        updated = replace(existing, enabled=bool(enabled))
        self._bindings[binding_id] = updated
        return BindingOutcome(True, updated, "updated", "")

    def delete_binding(self, binding_id: str) -> bool:
        return self._bindings.pop(binding_id, None) is not None

    def revert_to_defaults(self) -> None:
        """Clear all custom bindings and return to safe training mode."""
        self._bindings.clear()
        self._counter = 0
        self.training_mode = True

    def export_payload(
        self,
        profile_id: str,
        *,
        model: Any | None = None,
        feature_schema_version: str = FEATURE_SCHEMA_VERSION,
        confusing_poses: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Serialize bindings and optional numeric NN model as safe JSON data."""
        bindings_data = [
            {
                "binding_id": b.binding_id,
                "name": b.name,
                "mode": b.mode.value,
                "action_id": b.action_id,
                "enabled": bool(b.enabled),
                "sample_count": int(b.sample_count),
                "validated": bool(b.validated),
            }
            for b in self._bindings.values()
        ]
        model_data: dict[str, Any] | None = None
        if model is not None:
            model_data = {
                "profile_id": str(model.profile_id),
                "schema_version": str(model.schema_version),
                "mirror_x": bool(model.mirror_x),
                "train_sessions": [str(s) for s in model.train_sessions],
                "vectors": [[float(v) for v in row] for row in model.vectors],
                "labels": [str(lbl) for lbl in model.labels],
                "positive_labels": sorted(str(lbl) for lbl in model.positive_labels),
                "negative_labels": sorted(str(lbl) for lbl in model.negative_labels),
                "distance_threshold": float(model.distance_threshold),
                "ambiguity_margin": float(model.ambiguity_margin),
                "score_is_probability": False,
            }
        return {
            "bundle_schema": CUSTOM_BUNDLE_SCHEMA,
            "profile_id": str(profile_id),
            "feature_schema_version": str(feature_schema_version),
            "bindings": bindings_data,
            "model": model_data,
            "confusing_poses": [str(p) for p in confusing_poses],
        }


@dataclass(frozen=True)
class PersistenceOutcome:
    """Validated result of loading a profile's custom gesture JSON bundle."""

    ok: bool
    reason: str
    profile_id: str
    loaded_count: int = 0
    rejected_count: int = 0
    warnings: tuple[str, ...] = ()
    model: Any | None = None
    confusing_poses: tuple[str, ...] = ()
    session_state: SessionState = SessionState.PAUSED


def _is_finite_real(val: object) -> bool:
    return (
        val is not None
        and not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
    )


def _validate_model_dict(
    raw: object,
    *,
    expected_profile_id: str,
    expected_feature_version: str,
) -> tuple[Any | None, str]:
    if raw is None:
        return None, "none"
    if not isinstance(raw, dict):
        return None, "invalid_model_type"
    if raw.get("profile_id") != expected_profile_id:
        return None, "model_profile_mismatch"
    if raw.get("schema_version") != expected_feature_version:
        return None, "model_feature_version_mismatch"

    dist_thr = raw.get("distance_threshold")
    amb_margin = raw.get("ambiguity_margin")
    if not _is_finite_real(dist_thr) or float(dist_thr) <= 0.0:  # type: ignore[arg-type]
        return None, "invalid_distance_threshold"
    if not _is_finite_real(amb_margin) or float(amb_margin) < 0.0:  # type: ignore[arg-type]
        return None, "invalid_ambiguity_margin"

    vectors_raw = raw.get("vectors")
    labels_raw = raw.get("labels")
    if not isinstance(vectors_raw, list) or not isinstance(labels_raw, list):
        return None, "invalid_model_arrays"
    if len(vectors_raw) == 0 or len(vectors_raw) != len(labels_raw):
        return None, "model_length_mismatch"

    parsed_vectors: list[tuple[float, ...]] = []
    for row in vectors_raw:
        if not isinstance(row, list) or len(row) != FEATURE_DIM:
            return None, "invalid_vector_dim"
        if not all(_is_finite_real(v) for v in row):
            return None, "non_finite_vector_value"
        parsed_vectors.append(tuple(float(v) for v in row))

    if not all(isinstance(lbl, str) and bool(lbl.strip()) for lbl in labels_raw):
        return None, "invalid_label_entry"

    train_sessions_raw = raw.get("train_sessions", [])
    pos_raw = raw.get("positive_labels", [])
    neg_raw = raw.get("negative_labels", [])
    if not all(isinstance(x, list) for x in (train_sessions_raw, pos_raw, neg_raw)):
        return None, "invalid_model_metadata"

    # Lazy import avoids circular import with aeris.control.custom_pose.
    from aeris.control.custom_pose import TrainedPoseModel

    model = TrainedPoseModel(
        profile_id=expected_profile_id,
        schema_version=expected_feature_version,
        mirror_x=bool(raw.get("mirror_x", False)),
        train_sessions=tuple(str(s) for s in train_sessions_raw),
        vectors=tuple(parsed_vectors),
        labels=tuple(str(lbl) for lbl in labels_raw),
        positive_labels=frozenset(str(lbl) for lbl in pos_raw),
        negative_labels=frozenset(str(lbl).lower() for lbl in neg_raw),
        distance_threshold=float(dist_thr),  # type: ignore[arg-type]
        ambiguity_margin=float(amb_margin),  # type: ignore[arg-type]
        score_is_probability=False,
    )
    return model, "ok"


def save_profile_bundle(
    path: str | Path,
    registry: GestureBindingRegistry,
    profile_id: str,
    *,
    model: Any | None = None,
    feature_schema_version: str = FEATURE_SCHEMA_VERSION,
    confusing_poses: tuple[str, ...] = (),
) -> tuple[bool, str]:
    """Atomically save safe JSON custom bindings + optional numeric model."""
    if not profile_id or not str(profile_id).strip():
        return False, "missing_profile_id"
    if model is not None and model.profile_id != profile_id:
        return False, "model_profile_mismatch"

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = registry.export_payload(
        profile_id,
        model=model,
        feature_schema_version=feature_schema_version,
        confusing_poses=confusing_poses,
    )
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)

    fd, tmp_name = tempfile.mkstemp(prefix=".aeris_custom_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except OSError:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        return False, "write_failed"
    return True, "saved"


def load_profile_bundle(
    path: str | Path,
    registry: GestureBindingRegistry,
    expected_profile_id: str,
    *,
    expected_feature_version: str = FEATURE_SCHEMA_VERSION,
) -> PersistenceOutcome:
    """Safely load & revalidate JSON bindings + model while keeping control PAUSED."""
    target = Path(path)
    if not target.is_file():
        return PersistenceOutcome(False, "file_not_found", expected_profile_id)

    try:
        raw_text = target.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return PersistenceOutcome(False, "invalid_json", expected_profile_id)

    if not isinstance(data, dict):
        return PersistenceOutcome(False, "invalid_bundle_type", expected_profile_id)
    if data.get("bundle_schema") != CUSTOM_BUNDLE_SCHEMA:
        return PersistenceOutcome(False, "unsupported_bundle_schema", expected_profile_id)
    if data.get("profile_id") != expected_profile_id:
        return PersistenceOutcome(False, "profile_mismatch", expected_profile_id)
    if data.get("feature_schema_version") != expected_feature_version:
        return PersistenceOutcome(False, "incompatible_feature_version", expected_profile_id)

    model, model_reason = _validate_model_dict(
        data.get("model"),
        expected_profile_id=expected_profile_id,
        expected_feature_version=expected_feature_version,
    )
    if model_reason not in ("none", "ok"):
        return PersistenceOutcome(False, model_reason, expected_profile_id)

    bindings_raw = data.get("bindings")
    if not isinstance(bindings_raw, list):
        return PersistenceOutcome(False, "invalid_bindings_list", expected_profile_id)

    # Clear prior bindings and keep control PAUSED / training mode until authorized.
    registry.revert_to_defaults()
    loaded = 0
    rejected = 0
    warnings: list[str] = []

    for entry in bindings_raw:
        if not isinstance(entry, dict):
            rejected += 1
            warnings.append("Skipped malformed binding entry.")
            continue
        name = entry.get("name")
        mode_raw = entry.get("mode")
        action_id = entry.get("action_id")
        if not (isinstance(name, str) and isinstance(mode_raw, str) and isinstance(action_id, str)):
            rejected += 1
            warnings.append("Skipped binding with missing string fields.")
            continue
        try:
            mode = SessionMode(mode_raw)
        except ValueError:
            rejected += 1
            warnings.append(f"Skipped binding '{name}': unknown mode '{mode_raw}'.")
            continue

        add_res = registry.add_binding(name, mode, action_id, confirm_replace=False)
        if not add_res.ok or add_res.binding is None:
            rejected += 1
            warnings.append(add_res.warning or f"Rejected binding '{name}': {add_res.reason}.")
            continue

        loaded += 1
        bid = add_res.binding.binding_id
        was_validated = bool(entry.get("validated", False))
        sample_count = int(entry.get("sample_count", 0)) if _is_finite_real(entry.get("sample_count", 0)) else 0
        if was_validated and model is not None:
            registry.mark_validated(bid, sample_count)
            if bool(entry.get("enabled", False)):
                registry.set_enabled(bid, True)
        elif bool(entry.get("enabled", False)):
            warnings.append(f"Kept '{name}' disabled: missing validated model.")

    confusing_raw = data.get("confusing_poses", [])
    confusing = tuple(str(p) for p in confusing_raw) if isinstance(confusing_raw, list) else ()
    # Always guarantee PAUSED / training_mode True after restore.
    registry.training_mode = True
    return PersistenceOutcome(
        ok=True,
        reason="loaded_paused",
        profile_id=expected_profile_id,
        loaded_count=loaded,
        rejected_count=rejected,
        warnings=tuple(warnings),
        model=model,
        confusing_poses=confusing,
        session_state=SessionState.PAUSED,
    )

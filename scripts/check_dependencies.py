"""Repeatable, non-interactive dependency diagnostic for AERIS Phase 1.

Checks the active Python interpreter, OpenCV provider uniqueness, required
library imports, MediaPipe Tasks HandLandmarker accessibility, and an
in-memory synthetic ArUco ID 7 generation + detection test.

Does not open cameras, record audio, open GUIs, download models, write image
files, or call external APIs.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import struct
import sys
from typing import Callable

OPENCV_CANDIDATES = (
    "opencv-python",
    "opencv-contrib-python",
    "opencv-python-headless",
    "opencv-contrib-python-headless",
)

CORE_PACKAGES = (
    "numpy",
    "mediapipe",
    "PySide6",
    "pytest",
)


def _normalize_dist_name(name: str) -> str:
    return name.lower().replace("_", "-")


def find_opencv_distributions() -> list[tuple[str, str]]:
    """Return installed (name, version) pairs for OpenCV providers."""
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for dist in importlib.metadata.distributions():
        raw_name = dist.metadata.get("Name") or ""
        norm = _normalize_dist_name(raw_name)
        if norm in OPENCV_CANDIDATES or norm.startswith("opencv-"):
            if norm not in seen:
                seen.add(norm)
                found.append((raw_name, dist.version))
    found.sort(key=lambda item: item[0].lower())
    return found


def get_dist_version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def print_result(ok: bool, label: str, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    suffix = f" — {detail}" if detail else ""
    print(f"[{status}] {label}{suffix}")


def run_check(label: str, fn: Callable[[], str]) -> bool:
    try:
        detail = fn()
        print_result(True, label, detail)
        return True
    except Exception as exc:  # noqa: BLE001
        print_result(False, label, f"{type(exc).__name__}: {exc}")
        return False


def check_opencv_provider() -> str:
    providers = find_opencv_distributions()
    if len(providers) == 0:
        raise RuntimeError(
            "No OpenCV distribution found. Install exactly one provider "
            "(for example, opencv-contrib-python) via the project .venv pip."
        )
    if len(providers) > 1:
        names = ", ".join(f"{name}=={version}" for name, version in providers)
        raise RuntimeError(
            f"Multiple OpenCV providers detected ({names}). They share the cv2 "
            "namespace and can conflict. Rebuild a clean .venv with exactly one "
            "OpenCV provider instead of using --no-deps."
        )
    name, version = providers[0]
    return f"{name}=={version}"


def check_import(module_name: str) -> str:
    mod = importlib.import_module(module_name)
    version = getattr(mod, "__version__", None)
    return f"imported ({version})" if version else "imported"


def check_mediapipe_hand_landmarker() -> str:
    from mediapipe.tasks.python import vision  # type: ignore[import-untyped]

    cls = getattr(vision, "HandLandmarker", None)
    if cls is None:
        raise AttributeError(
            "mediapipe.tasks.python.vision.HandLandmarker is not available."
        )
    return f"{cls.__module__}.{cls.__qualname__}"


def _generate_aruco_marker(aruco_mod, dictionary, marker_id: int, size_px: int):
    if hasattr(aruco_mod, "generateImageMarker"):
        return aruco_mod.generateImageMarker(dictionary, marker_id, size_px), "generateImageMarker"
    if hasattr(aruco_mod, "drawMarker"):
        return aruco_mod.drawMarker(dictionary, marker_id, size_px), "drawMarker (legacy fallback)"
    raise AttributeError(
        "Neither cv2.aruco.generateImageMarker nor cv2.aruco.drawMarker is available."
    )


def _detect_aruco_markers(aruco_mod, image, dictionary):
    if hasattr(aruco_mod, "ArucoDetector") and hasattr(aruco_mod, "DetectorParameters"):
        params = aruco_mod.DetectorParameters()
        detector = aruco_mod.ArucoDetector(dictionary, params)
        corners, ids, _rejected = detector.detectMarkers(image)
        return corners, ids, "ArucoDetector.detectMarkers"
    if hasattr(aruco_mod, "detectMarkers"):
        params = (
            aruco_mod.DetectorParameters_create()
            if hasattr(aruco_mod, "DetectorParameters_create")
            else None
        )
        corners, ids, _rejected = aruco_mod.detectMarkers(image, dictionary, parameters=params)
        return corners, ids, "detectMarkers (legacy fallback)"
    raise AttributeError(
        "Neither cv2.aruco.ArucoDetector nor cv2.aruco.detectMarkers is available."
    )


def check_aruco_synthetic_marker() -> str:
    import cv2  # type: ignore[import-untyped]
    import numpy as np  # type: ignore[import-untyped]

    aruco = getattr(cv2, "aruco", None)
    if aruco is None:
        raise AttributeError(
            "cv2.aruco is missing. Install an ArUco-enabled OpenCV provider "
            "(such as opencv-contrib-python) in a clean .venv."
        )
    if not hasattr(aruco, "DICT_4X4_50"):
        raise AttributeError("cv2.aruco.DICT_4X4_50 is missing.")
    if not hasattr(aruco, "getPredefinedDictionary"):
        raise AttributeError("cv2.aruco.getPredefinedDictionary is missing.")

    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    marker_id = 7
    marker_size = 200
    margin = 40

    marker, gen_api = _generate_aruco_marker(aruco, dictionary, marker_id, marker_size)

    canvas = np.full(
        (marker_size + 2 * margin, marker_size + 2 * margin),
        255,
        dtype=np.uint8,
    )
    canvas[margin : margin + marker_size, margin : margin + marker_size] = marker

    _corners, ids, det_api = _detect_aruco_markers(aruco, canvas, dictionary)
    detected_ids = [] if ids is None else [int(x) for x in ids.flatten().tolist()]
    if marker_id not in detected_ids:
        raise RuntimeError(
            f"Expected ArUco marker ID {marker_id}, detected: {detected_ids}"
        )
    return (
        f"ID {marker_id} detected in synthetic memory image "
        f"(gen={gen_api}, detect={det_api})"
    )


def main() -> int:
    bits = struct.calcsize("P") * 8
    print(f"Interpreter: {sys.executable}")
    print(f"Version: {sys.version.splitlines()[0]}")
    print(f"Architecture: {bits}-bit")
    print("Installed metadata versions:")
    for pkg in CORE_PACKAGES:
        ver = get_dist_version(pkg)
        print(f"  - {pkg}: {ver if ver is not None else 'NOT INSTALLED'}")

    providers = find_opencv_distributions()
    if providers:
        for name, ver in providers:
            print(f"  - OpenCV provider: {name}=={ver}")
    else:
        print("  - OpenCV provider: NOT INSTALLED")

    print("\nChecks:")
    results = [
        run_check("Single OpenCV provider", check_opencv_provider),
        run_check("Import numpy", lambda: check_import("numpy")),
        run_check("Import mediapipe", lambda: check_import("mediapipe")),
        run_check("Import cv2", lambda: check_import("cv2")),
        run_check("Import PySide6.QtCore", lambda: check_import("PySide6.QtCore")),
        run_check("Import PySide6.QtWidgets", lambda: check_import("PySide6.QtWidgets")),
        run_check("Import pytest", lambda: check_import("pytest")),
        run_check("MediaPipe Tasks HandLandmarker accessible", check_mediapipe_hand_landmarker),
        run_check("Synthetic ArUco DICT_4X4_50 ID 7", check_aruco_synthetic_marker),
    ]

    passed = sum(results)
    total = len(results)
    print(f"\nSummary: {passed}/{total} checks passed.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

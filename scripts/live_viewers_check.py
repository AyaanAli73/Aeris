"""Interactive live Windows check: Slides/Canvas (10), Media (13.1), 3D Viewer (13.2-13.5).

Zero webcam auto-open, zero OS mouse/keyboard injection, zero network calls.
Tests real QtWebEngineView rendering of offline scene.html (strict CSP
connect-src 'none'), Rotate/Move/Zoom/Reset/One-Hand slider, viewer-local
QtMediaBackend (never modifies system volume), and offline Slides viewer.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget

from aeris.ui.media import MediaViewerPanel
from aeris.ui.model_viewer import ModelViewerPanel
from aeris.ui.slides import SlideViewerPanel
from aeris.ui.theme import build_stylesheet


def main() -> int:
    app = QApplication(sys.argv)
    win = QMainWindow()
    win.setWindowTitle("AERIS Live Viewers Check — Slides / Media / 3D (Offline)")
    win.resize(1060, 700)
    win.setStyleSheet(build_stylesheet())

    tabs = QTabWidget(win)
    viewer3d = ModelViewerPanel(use_webengine=True)
    slides = SlideViewerPanel()
    media = MediaViewerPanel()

    print(f"[VIEWERS] 3d_backend={viewer3d.backend_kind}", flush=True)
    viewer3d.command_applied.connect(
        lambda payload: print(f"[3D] cmd={payload.get('action')} tool={payload.get('tool')}", flush=True)
    )
    media.state_changed.connect(
        lambda st: print(f"[MEDIA] state={st}", flush=True)
    )
    media.volume_changed.connect(
        lambda v: print(f"[MEDIA] viewer_vol={v:.2f} (system untouched)", flush=True)
    )

    tabs.addTab(viewer3d, "1. 3D Viewer (WebEngine GPU)")
    tabs.addTab(slides, "2. Slides & Draw (T10)")
    tabs.addTab(media, "3. Local Media (Viewer Audio)")
    win.setCentralWidget(tabs)
    win.show()

    rc = app.exec()
    media.stop_playback()
    print("[VIEWERS] closed cleanly", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

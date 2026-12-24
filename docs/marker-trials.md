# Phase 4 Marker & Lighting Trial Log (Part 4.5)

> **Important:** Synthetic fixtures in `tests/test_marker_robustness.py` verify software rules only and are **not** proof of physical webcam accuracy. Manual rows stay **Pending** until tested with a real matte printed card and fitted sleeves.

## Trial Matrix

| Scenario | Expected Rule | Synthetic Software Outcome | Manual Physical Outcome |
| --- | --- | --- | --- |
| Normal light (ID `07` + sleeves) | ID `07` decoded; near-tip sleeve evidence OK | **PASS** (ID `7`, near-tip match `>= 0.9`) | **Pending** |
| Side lighting (brightness gradient) | ID `07` still decoded on unmirrored frame | **PASS** (ID `7`) | **Pending** |
| Glare / bright specular patch | No false colour-only lock; report unreadable if lost | **PASS** (never activates without ID `7`) | **Pending** |
| Tag rotation (30°) | ID `07` decoded cleanly | **PASS** (ID `7`) | **Pending** |
| Green background away from tips | ID `07` decoded; background ignored by tip ROI | **PASS** (ID `7`, ROI score `0.0`) | **Pending** |
| Blue object away from tips | ID `07` decoded; object ignored by tip ROI | **PASS** (ID `7`, ROI score `0.0`) | **Pending** |
| Hidden/covered wrist tag, sleeves visible | No ID decoded; **colour alone NEVER activates lock** | **PASS** (`markers=()`, `allow_practice=False`) | **Pending** |
| Duplicate ID `07` in frame | Ambiguity preserved; practice stays disabled | **PASS** (`duplicate_ids=(7,)`, `allow_practice=False`) | **Pending** |
| Mild blur / partial obstruction | No false ID; clear reposition hint if missed | **PASS** (tested honestly) | **Pending** |
| Both hands present (ID `07` + ID `23`) | Both IDs decoded separately | **PASS** (`{7, 23}`, no duplicates) | **Pending** |

## Phase 4 Manual Completion Check (Pending)

1. Check **ID `07`**, **ID `23`**, and a frame with **no marker** under normal desk lighting.
2. Repeat with **side lighting**, a **green background**, and with the **wrist marker covered** (sleeves only) — confirm colour alone never activates the hand lock.
3. If the print is unreadable, inspect:
   - Printed black-square size (`40 mm`)
   - Camera angle and matte flatness (avoid glare)
   - Whether the image was flipped before detection (decoding must always use the **unmirrored** analysis frame).

# AERIS Wearable Preparation (Phase 4, Part 4.1)

AERIS uses a printed **ArUco `DICT_4X4_50`** wrist marker as the primary visual cue to select one control hand (`ID 07`), with an optional second-hand marker (`ID 23`) reserved for later dual-hand work.

> **Important:** Printed marker IDs identify a **control track**, not a person's identity or security authorization.

## Generated Print Assets (`assets/markers/`)

Regenerate all printable 300 DPI assets anytime with:

```powershell
.\.venv\Scripts\python.exe .\scripts\make_markers.py
```

| File | Content | Black Square Size |
| --- | --- | --- |
| `assets/markers/aruco_id07_40mm.png` | Primary control hand (recommended) | `40 mm` (`472 px` @ 300 DPI) |
| `assets/markers/aruco_id07_30mm.png` | Primary compact backup | `30 mm` (`354 px` @ 300 DPI) |
| `assets/markers/aruco_id23_40mm.png` | Optional second hand | `40 mm` (`472 px` @ 300 DPI) |
| `assets/markers/aruco_id23_30mm.png` | Optional second compact backup | `30 mm` (`354 px` @ 300 DPI) |
| `assets/markers/aeris_marker_sheet_a4.png` | Combined A4 sheet + `50 mm` reference bar | `30 mm` & `40 mm` |

## Assembly & Safety Guidelines

- Print on **matte paper** at **100% / Actual size** (disable *Fit to Page* / *Shrink to Fit*) to avoid glare and scale errors.
- Always keep the full **quiet white margin** (`8 mm`) intact outside the black border when cutting along the outer grey cut line.
- Glue or tape the cut card flat onto a **stiff, matte backing card** (cardstock or thin cardboard) so it does not curl during wrist movement.
- Attach to a **comfortable, loose-fitting band** (soft Velcro or fabric strap). Avoid tight elastic or sharp corners that restrict circulation or scratch skin.
- Mount the marker **facing the webcam** in your normal relaxed working pose.
- **Keep spare copies and unused ID 23 cards out of camera view** so they cannot distract or confuse detection.

## Physical Verification Checklist (Pending User Execution)

- [ ] Print `assets/markers/aeris_marker_sheet_a4.png` (or roadmap workbook print kit page 24) at **100% / Actual size** on matte paper.
- [ ] Measure the **50 mm reference line** with a ruler; confirm it reads `50 mm` (±1 mm).
- [ ] Measure the **ID 07 black square**; confirm it measures **`40 mm`**.
- [ ] Cut along the outer cut line leaving the full white margin intact.
- [ ] Mount flat on a stiff card on a comfortable wristband facing the webcam.
- [ ] Place spare markers out of camera view and verify readability under normal desk lighting.

## Finger Sleeves (Part 4.2)

Colour sleeves provide **supporting evidence only** alongside the printed **ID 07** wrist marker. They can **never** substitute for the wrist tag. No camera frames are stored during sleeve fitting.

### Patch Placement & Size

- **Index finger (Landmark `8`):** Matte **lime-green** patch.
- **Thumb (Landmark `4`):** Matte **blue** patch.
- Keep finger joints (DIP / PIP / IP) and enough surrounding skin/hand outline uncovered so MediaPipe can still localize all 21 landmarks accurately.
- **Reduce patch size** if a patch wraps over a joint or causes landmark jitter.

### Lighting & Angle Tips

- Use **matte** tape or fabric (avoid glossy tape that washes out to white under desk lamps).
- Avoid wearing or sitting in front of green or blue surfaces that match the patches.
- Face the palm/sleeves cleanly toward the webcam and check both **open hand** and **pinch** poses.

### Bare-Hand vs. Sleeves Checklist (Pending User Execution)

- [ ] Test bare hand open and pinched; confirm landmarks `0`, `4`, `8`, `12` are steady.
- [ ] Fit matte lime-green index (`8`) and matte blue thumb (`4`) sleeves leaving joints visible.
- [ ] Repeat open hand and pinch; confirm landmarks `4` and `8` remain accurate without occlusion.
- [ ] If a patch hides a joint or shifts a landmark, trim it smaller and note observed occlusion.

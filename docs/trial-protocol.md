# AERIS Paired A/B Practice Trial Protocol (Phase 15 Part 15.3)

> **Privacy & Safety Rule:** All A/B comparisons run strictly in **internal Practice mode** with consenting adult volunteers. **Version A (camera-only continuity) must NEVER be enabled for real Windows desktop release.** Do **not** record face, audio, or video by default — store anonymized codes (`P01`, `P02`, …) and numeric outcomes only.

---

## 1. Conditions & Counterbalancing

| Code | Description | Desktop Release Eligible? |
| :---: | --- | :---: |
| **`A_camera_only`** | Camera-only hand continuity selection (no wristband/sleeves) | **NO (Practice only)** |
| **`B_marker_sleeves`** | Printed ArUco `ID 07` wrist marker + supplemental green/blue finger sleeves | Yes (after T02/T04/T11 gates pass) |

**Alternating start order** (`assigned_order_for_participant(n)`):
- Odd participants (`P01`, `P03`, `P05`, …): **`A` first → `B` second** (`order_group = A_first`)
- Even participants (`P02`, `P04`, `P06`, …): **`B` first → `A` second** (`order_group = B_first`)

---

## 2. Matched Controls (Identical Across A and B)

Before running a pair, confirm all of the following match between `A` and `B` (`validate_paired_conditions`):
1. **Same hardware** (laptop, webcam, display resolution/DPI)
2. **Same room lighting** (recorded as `lighting_label`, no window glare change between A and B)
3. **Same practice target sizes** (`target_size_px`, e.g., `64`)
4. **Same warm-up duration** (`warmup_s`, e.g., `60`)
5. **Same calibrated settings profile** (`settings_profile`)

---

## 3. Standard Task per Condition

1. Obtain informed consent (`consent_recorded = yes`). Assign anonymized code (`P01`…).
2. Run matched warm-up (`warmup_s` seconds) inside Practice mode.
3. **Click 20 practice targets** — record `targets_hit` and `targets_missed`.
4. **Run 10 distractor hand movements** (second unmarked hand waves/crosses beside frame) — record `unwanted_distractor_actions`.
5. **Type one fixed practice phrase** (e.g., `"hello class 12"`) — record `phrase_final_errors` and `phrase_corrections`.
6. Trigger one deliberate marker hide/loss if applicable — record `recovery_time_s` (blank with `missing_data_reason` if not observed).
7. Ask participant to rate **Effort (`1` = very low, `5` = very high)**.
8. Log any deviations from protocol in `deviations`.

---

## 4. Recording & Honest Status

- Record actual observed rows into a copy of [`evidence/trial-template.csv`](../evidence/trial-template.csv).
- **Never fabricate volunteer data.** Until real consented sessions are conducted, every live trial row remains **`PENDING`**.

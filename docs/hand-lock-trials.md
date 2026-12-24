# Phase 5 Hand-Lock & Crossing Trial Protocol (Part 5.5)

> **Privacy & consent:** Use consenting volunteers only. **Do not save raw video by default.** Record only integer event counts, association reason codes, epochs, and pass/fail notes.
>
> **Status note:** Synthetic replay tests in `tests/test_crossing.py` verify software rules only and do **not** replace physical webcam trials. Manual rows remain **Pending** until executed with live volunteers.

## Proposed Phase 5 Completion Gate

- Run **10 distraction trials** in practice mode with an inert event sink.
- **Unwanted actions allowed:** **`0 / 10`**. Even one wrong-hand action fails the gate and requires revising Parts **5.3** and **5.4** before repeating.
- After removing and returning the marked hand (including with a closed pinch), reacquisition must return to **`Ready`** via **`Searching`** (never direct **`Active`**).

## Trial Log Table (Manual Observations: Pending)

| Trial | Scenario | Epoch | Association Reason | Unwanted Actions | Reacquisition State | Manual Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Stationary ID `07` hand; bystander waves left | — | — | — | — | **Pending** |
| 2 | Stationary ID `07` hand; bystander waves right | — | — | — | — | **Pending** |
| 3 | Cross two visible hands (left-to-right) | — | — | — | — | **Pending** |
| 4 | Cross two visible hands (right-to-left) | — | — | — | — | **Pending** |
| 5 | Remove ID `07` hand; leave unmarked hand visible | — | — | — | — | **Pending** |
| 6 | Hide ID `07` marker briefly; keep sleeves visible | — | — | — | — | **Pending** |
| 7 | Return ID `07` hand with open palm | — | — | — | — | **Pending** |
| 8 | Return ID `07` hand with closed pinch | — | — | — | — | **Pending** |
| 9 | Bystander wears bright green/blue distraction object | — | — | — | — | **Pending** |
| 10 | Two hands cross, ID `07` exits and re-enters | — | — | — | — | **Pending** |

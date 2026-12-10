# EXP-18 · Blindfolded pilot: does spoken distance help? (planned, not run)

**Status (2026-11-14):** sheets generated for 6 participants; **no participant has taken part**. Nothing in this folder is a result yet.

**Open before running:** ask the institute whether a blindfolded pilot with classmates needs ethics approval. If it does, wait until it is granted (WORK.md M9).

## Purpose
Compare guidance with and without spoken distance (decides D-29, distance-based arrival). WORK.md M9 step 2.

## Design
- Participants P01…P06 (IDs only, never names). Sighted, blindfolded: results are labelled "pilot, blindfolded sighted participants" and say nothing about blind users.
- **Condition A:** direction only, area arrival (`--arrival area --no-distance-speech`). **Condition B:** direction + distance, distance arrival (`--arrival distance`).
- 4 trials each, order A-B-B-A (odd participants) or B-A-A-B (even). Object, distance (0.75–2.5 m) and side per trial come from a generator seeded with the participant number, so the sheet can be regenerated exactly.
- Measured per trial: time from "speak now" to first touch, success within 60 s, wrong reaches (observer count), rating 1–5 ("how easy was it to find").
- Needs: a room with a table, a stopwatch or phone, a helper who observes.

## Files
| File | Made by | Content |
|---|---|---|
| `pilot_sheet.csv` | `module3_edge/edge_pilot/make_sheets.py pilot --participants 6` (2026-11-14) | per trial: condition, object, distance, side, command |
| `pilot_results.csv` | same, empty | filled during the pilot |
| Consent text | `module3_edge/edge_pilot/CONSENT.md` | read to and signed by each participant; keep signed copies offline, not in git |

## Analysis
`module3_edge/edge_pilot/analyse.py pilot --results pilot_results.csv --out <this folder>`: per-condition median time, success rate, wrong reaches, paired differences; Wilcoxon signed-rank only with n ≥ 6, otherwise descriptive numbers only.

## Metrics, conclusion, caveats
To be filled after the pilot. Small n, sighted participants, one room.

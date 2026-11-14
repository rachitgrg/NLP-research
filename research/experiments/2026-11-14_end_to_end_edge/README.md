# EXP-17 · End-to-end scripted sessions, edge profile (planned, not run)

**Status (2026-11-14):** plan and empty sheets generated; **no session has been run**. Nothing in this folder is a result yet.

## Purpose
Check that the whole edge profile works offline from a spoken request to arrival: speech → detector → distance model → clip guidance. WORK.md M9 step 1.

## Design
- 6 objects (bottle, cup, cell phone, book, keys, watch on a table) × English / Hindi = 12 sessions, one attempt each, start 2 m from the table.
- Edge profile, network off: Airplane mode, and `Test-NetConnection 8.8.8.8 -Port 53 -InformationLevel Quiet` must print `False`.
- Keys and watch are not among the 49 edge classes: on the laptop they go to the YOLOE fallback (`detector_path=open-vocab-laptop-only`, direction only, no distance). Report them apart from the 4 edge-class objects.
- Detector: whichever D-30 picks after run 4 (record it in the session log's `detector_path` column).

## Files
| File | Made by | Content |
|---|---|---|
| `session_plan.csv` | `module3_edge/edge_pilot/make_sheets.py sessions` (2026-11-14) | session ID, object, language, `--scenario` label, command |
| `observations.csv` | same, empty | filled by the helper: what was said / heard, guidance OK, finish, tape-measured distance at arrival |
| `module3_edge/edge_runtime/logs/`, `module2_vision/tools/results/session_latency_<date>.csv` | the assistant | events and per-stage timings (copy the session rows here after the run) |

## Before running
- Clips rendered 2026-11-14 (`edge_voice/render_clips.py --languages en hi --hindi-approved`: 82 clips per language; English Microsoft David, Hindi Microsoft Hemant, 16 kHz mono). Listen to a few before the first session.
- Run 4 finished and D-30 decided.

## Analysis
`module3_edge/edge_pilot/analyse.py sessions --log <session_latency CSV> --observations observations.csv --out <this folder>` (`--log` can be given more than once; see `module3_edge/README.md`).

## Metrics, conclusion, caveats
To be filled after the sessions. One tester, one room: a functional check, not an accuracy claim.

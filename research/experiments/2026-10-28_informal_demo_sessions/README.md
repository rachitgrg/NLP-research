# Informal demo sessions (2026-10-27 to 2026-10-30): not citable

| Field | Value |
|---|---|
| What | Session logs the assistant wrote while the user tried it informally (practice, the 2026-10-28 faculty evaluation demo, a later check). No scenario sheet, no fixed object placement, no observer notes. |
| Produced by | `module2_vision/assistant.py` → `navigation` session log (`tools/results/session_latency_<date>.csv`), phase-1 code (tag `v1-offline-laptop`) |
| Moved here | 2026-11-07 (M0 cleanup, D-23) from `module2_vision/tools/results/`; files unchanged |
| Status | **Informal. Not scripted, not a result, not citable.** Kept so the logs stay traceable. |

## Files

| File | Rows | Content |
|---|---|---|
| `session_latency_2026-10-27_022725.csv` | 12 | Rows 1–4 (02:27–02:30, scenarios `E4/E5/H4/H5_*_fix`) are the EXP-09 re-run, byte-identical to the frozen copy in `../2026-10-27_offline_end_to_end/`. Rows 5–8 (03:03–03:09, no scenario name; committed in `932c8b8`) are the user's informal sessions noted in the EXP-09 README. Rows 9–12 (15:44–15:52, no scenario name) were added later the same day and first committed on 2026-11-07. |
| `session_latency_2026-10-28.csv` | 9 | 2026-10-28 (evaluation day): 4 `arrived` (cell phone, icard, glasses, bottle), 5 `stopped` (earbuds, bottle, pen, "fix" = a misheard request, keys). |
| `session_latency_2026-10-30.csv` | 1 | 2026-10-30: bottle, `arrived`. |

Counts above were read from the CSVs (`target` and `finish_reason` columns) on 2026-11-07.

## Caveats
- One user, uncontrolled scenes and distances; no record of object placement, lighting or what was said.
- `stopped` means the session was ended by the user; the logs don't say why.
- Rows 5–12 of the 10-27 file have no scenario name and are excluded from EXP-09 (see its README).

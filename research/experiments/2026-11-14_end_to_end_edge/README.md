# EXP-17 · End-to-end scripted sessions, edge profile (completed 2026-12-07)

**Status (2026-12-07):** **Complete (12/12 scripted offline sessions run by the author on desk with `r4a` 200-ep + `EXP-20` feature head, `target_conf = 0.15`, Wi-Fi/network off).** Analysed in `sessions_analysis_2026-12-07_190500.{csv,json}` (`table_15_sessions_exp17.md`). Single-tester tabletop functional evaluation under dim lighting and blurry laptop webcam; arrival distances hand-approximated rather than tape-measured (no blind-user accuracy claim).

## Purpose
Check that the whole edge profile works offline from a spoken request to arrival: speech → detector → distance model → clip guidance. WORK.md M9 step 1.

## Design
- 6 objects (bottle, cup, cell phone, book, keys, watch on a table) × English / Hindi = 12 sessions, one attempt each, start 2 m from the table.
- Edge profile, network off: Airplane mode, and `Test-NetConnection 8.8.8.8 -Port 53 -InformationLevel Quiet` must print `False`.
- Keys and watch are not among the 49 edge classes: on the laptop they go to the YOLOE fallback (`detector_path=open-vocab-laptop-only`, direction only, no distance). Report them apart from the 4 edge-class objects.
- Detector (`D-30` resolved `2026-12-07`): `--profile edge --detector r4a --distance-model feature --arrival distance --no-obstacles` (auto-discovers latest `r4a` feature head `2026-12-07_174728_feathead` and uses aligned `"prior"` guard; `run_exp17.py` sets `TARGET_CONFIDENCE_THRESHOLD=0.15` and `OPEN_VOCAB_CONFIDENCE_THRESHOLD=0.15` for the target class while non-target classes remain at `0.25`; logged in `session_latency_*.csv`).

## Files
| File | Made by | Content |
|---|---|---|
| `session_plan.csv` | `module3_edge/edge_pilot/make_sheets.py sessions` (2026-11-14) | session ID, object, language, `--scenario` label, command |
| `observations.csv` | same, empty | filled by the helper: what was said / heard, guidance OK, finish, tape-measured distance at arrival |
| `module3_edge/edge_runtime/logs/`, `module2_vision/tools/results/session_latency_<date>.csv` | the assistant | events and per-stage timings (copy the session rows here after the run) |

## Before running (verified `2026-12-07`)
- `.\.venv\Scripts\python.exe module2_vision\tools\offline_check.py` -> `Ready to run offline.`
- Webcam & clip check: `WEBCAM_0_OK: True`, `82` EN + `82` HI WAV clips rendered (`edge_voice/clips/`, English Microsoft David, Hindi Microsoft Hemant, 16 kHz mono). Listen to a few clips by ear (`edge_voice/clips/`) before starting.
- `D-30` resolved (`r4a` + `EXP-20` feature head), `"prior"` guard default aligned across `edge_config` & `edge_runtime`.

## Copy-paste run guide (12 desk sessions, network off)
1. Enable Airplane Mode / turn Wi-Fi off (the guided runner verifies `8.8.8.8:53` is unreachable automatically before starting).
2. Run a quick voice-skip sanity check (`bottle`) first if you want to test speaker volume + webcam focus:
```powershell
cd D:\NLP-Research\module3_edge
..\.venv\Scripts\python.exe edge_runtime\edge_assistant.py --profile edge --detector r4a --distance-model feature --arrival distance --no-obstacles --target bottle --duration 5
```
3. Run the **1-command interactive guided runner** (`edge_pilot/run_exp17.py`, supports pausing and resuming any time via `observations.csv`, auto-reads Whisper/arrival logs, prompts for guidance check + tape distance, and automatically runs `analyse.py sessions` at the end):
```powershell
cd D:\NLP-Research\module3_edge
..\.venv\Scripts\python.exe edge_pilot\run_exp17.py
```
   *(Place objects on a table starting ~**2.0 m** away; speak naturally in EN or HI during the 5 s mic prompt, follow spoken directions until arrival or press `q`/`Ctrl+C`; `keys` and `watch` automatically use the Phase-1 open-vocab YOLOE fallback.)*
4. Once `run_exp17.py` finishes and `analyse.py sessions` writes `sessions_analysis_*.{csv,json}`, update Phase 2 tables:
```powershell
cd D:\NLP-Research
.\.venv\Scripts\python.exe research\results\scripts\generate_phase2_tables.py --replace
```

## Metrics, conclusion, caveats (`sessions_analysis_2026-12-07_190500.{csv,json}`)
- **Summary:** **12 / 12 logged, 12 / 12 arrived, 12 / 12 `guidance_ok = yes`** (`max_event_bytes` 38–65 B, strictly below 100 B).
  - Overall: median first sighting **7.2 s** (`7.16 s`), median arrival **32.3 s** (`32.34 s`), median approx. arrival distance **0.25 m** (max **0.50 m**).
  - English (`n = 6`): median first sighting **5.5 s**, median arrival **38.2 s**, median distance **0.22 m** (max **0.50 m**).
  - Hindi (`n = 6`): median first sighting **8.7 s**, median arrival **28.3 s**, median distance **0.25 m** (max **0.40 m**).
- **Notable system behaviors observed:**
  - `S03` (`cell phone`, EN): Whisper transcribed `"Where is my cellphone?"` (one word), normalized to `"cellphone"`, logged to `unsupported_requests.csv`, and routed to `open-vocab-laptop-only` (`0.16 s` first sighting, `30.6 s` arrival, `no audio`). `S09` (HI) matched closed-set `"cell phone"` -> `edge-49` (`area (no distance)`).
  - Language ID: 5 of 6 Hindi sessions (`S07, S08, S10, S11, S12`) were auto-tagged `ur` by Whisper without a language hint; `choose_reply_language` safely fell back to `hi` audio clips and all 6 extracted the exact target.
  - Qualitative observations from the tester: `S04` flickered between `book` and `tv` briefly; `S05` shiny `keys` worked best against a solid background. Earlier overlap trials (`S02` at `0.25`) showed reduced confidence when a `person` box overlapped the object, motivating `target_conf = 0.15`.
- **Honest environment caveats (tester report):**
  1. Room lighting was dim and the laptop webcam slightly blurry.
  2. Arrival distances (`0.10–0.50 m`) were hand-approximated rather than read with a physical measuring tape.
  3. At ~**2.0 m** start distance, no target was detected initially until the user moved closer (consistent with M6 `256 x 320` small-object recall limits).
  4. Single sighted tester in one room: confirms offline end-to-end integration, not generalization to blind users.

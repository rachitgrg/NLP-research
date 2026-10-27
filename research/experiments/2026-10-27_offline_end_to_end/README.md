# EXP-09 · Offline end-to-end sessions (roadmap R9, claim C19)

**Status (2026-10-27): run 1 (10 sessions) and the watch/keys re-run after the fix (4 sessions) are done; 14/14 targets heard correctly, 10/10 sessions in the final configuration arrived.** `observations.csv` was filled in from the session log and the tester's verbal summary. Network off confirmed by the tester (2026-10-27): Airplane mode and Wi-Fi were off for every session, and `Test-NetConnection` printed `False`. **C19 passed.**

| | |
|---|---|
| Question | Does the full assistant (voice request → speech recognition → detection → spoken guidance) work with **no network connection**, in Hindi and English? How long does each stage take? |
| Pass criterion (C19) | Every session runs to its end with Wi-Fi off and no network error; the offline pre-flight passes. Accuracy is secondary (n is small) and is reported, not judged. |
| Script | `module2_vision/assistant.py --scenario <id>` (one search per run). The timings are logged automatically to `module2_vision/tools/results/session_latency_<date>.csv`. |
| Manual record | `observations.csv` in this folder: one row per session, filled in by hand (what was said, what was heard, whether the guidance made sense). |
| Settings | Whisper large-v3 on the GPU, language given (D-15); `OFFLINE_MODE=true` (default); obstacle warnings off for the desk (`--no-obstacles`); search timeout 60 s (`SEARCH_TIMEOUT_S`). |
| Camera | Laptop webcam (index 0). Optional repeat with a forward-facing USB camera (`--camera 1`) if one is available. |

## 1. Before you start (once)
1. Plug in the laptop charger (the GPU slows down on battery).
2. Put the objects on the desk: a **bottle**, a **cup**, your **phone**, a **bunch of keys**. Wear your **watch**.
3. Open PowerShell in the project folder and run the pre-flight while still online:
   ```powershell
   cd D:\NLP-Research\module2_vision
   ..\.venv\Scripts\python tools\offline_check.py
   ```
   It must end with **"Ready to run offline."** and list reply voices **en, hi**.
4. **Turn the network off:** switch on Airplane mode (Wi-Fi and Bluetooth off). Unplug any Ethernet cable.
5. Check that it really is off. This must **fail**:
   ```powershell
   Test-NetConnection 8.8.8.8 -Port 53 -InformationLevel Quiet
   ```
   It should print `False`. If it prints `True`, the network is still on: stop and fix that first.
6. Run the pre-flight again, now offline. It must still say "Ready to run offline."

## 2. The ten sessions
Run each row once. Wait for the "speak now" prompt; you have **5 seconds**. Say the request naturally; the wording below is only a suggestion (code-mixing such as "phone" in Hindi is fine).

**English sessions.** First set the language once in the PowerShell window:
```powershell
$env:ASR_LANGUAGE = "en"
```
Then one command per session:

| ID | Object (where) | Say | Command |
|---|---|---|---|
| E1 | bottle (on the desk) | "Where is my bottle?" | `..\.venv\Scripts\python assistant.py --no-obstacles --scenario E1_bottle` |
| E2 | phone (on the desk) | "Where is my phone?" | `..\.venv\Scripts\python assistant.py --no-obstacles --scenario E2_phone` |
| E3 | cup (on the desk) | "Find my cup." | `..\.venv\Scripts\python assistant.py --no-obstacles --scenario E3_cup` |
| E4 | watch (worn on the wrist) | "Where is my watch?" | `..\.venv\Scripts\python assistant.py --no-obstacles --scenario E4_watch` |
| E5 | keys (bunch, lying on the desk) | "Where are my keys?" | `..\.venv\Scripts\python assistant.py --no-obstacles --scenario E5_keys` |

**Hindi sessions.** Set the language once:
```powershell
$env:ASR_LANGUAGE = "hi"
```

| ID | Object (where) | Say (suggestion) | Command |
|---|---|---|---|
| H1 | bottle | "मेरी बोतल कहाँ है?" | `..\.venv\Scripts\python assistant.py --no-obstacles --scenario H1_bottle` |
| H2 | phone | "मेरा फ़ोन कहाँ है?" | `..\.venv\Scripts\python assistant.py --no-obstacles --scenario H2_phone` |
| H3 | cup | "मेरा कप ढूँढो।" | `..\.venv\Scripts\python assistant.py --no-obstacles --scenario H3_cup` |
| H4 | watch (worn) | "मेरी घड़ी कहाँ है?" | `..\.venv\Scripts\python assistant.py --no-obstacles --scenario H4_watch` |
| H5 | keys (on the desk) | "मेरी चाबी कहाँ है?" | `..\.venv\Scripts\python assistant.py --no-obstacles --scenario H5_keys` |

Why these five: bottle, phone and cup are in the fine-tuned 15-class model (closed set); watch and keys go through the open-vocabulary model (D-13, D-14). Cup was the most often misheard word in EXP-08, so it tests recognition too. A watch held in the hand and keys held in the hand are known failures (C16), so keep the watch on the wrist and the keys on the desk.

## 3. During each session
- After you speak, the terminal shows **Requested Target** and **Normalized Class**. Note what it heard.
- Follow the spoken directions: move the object (or the laptop) until it says the object is **directly in front of you**. The session then ends by itself (`arrived`).
- If the object is never found, the session ends after **60 s** (`timeout`). That's a valid result; don't restart it.
- If something goes wrong (wrong object heard, crash), press **Q** in the camera window and note it. Don't re-run silently: a second attempt gets its own row with `_retry` added to the ID (e.g. `--scenario H3_cup_retry`).
- At the end the terminal prints **Session timings** and **Logged to …**.

## 4. After each session, fill one row of `observations.csv`
| Column | What to write |
|---|---|
| `scenario` | E1_bottle … H5_keys |
| `said` | What you actually said |
| `heard_target` | The **Normalized Class** the terminal showed |
| `target_correct` | `yes` / `no` |
| `reply_language_ok` | `yes` if the replies were spoken in the language you used (Hindi voice for Hindi), else `no` |
| `guidance_ok` | `yes` if the left/right/ahead directions matched where the object really was, `no`, or `partly` |
| `finish` | `arrived` / `timeout` / `stopped (Q)` / `crash` |
| `network_off_checked` | `yes` if the step 5 check printed `False` before this session |
| `notes` | Anything odd: hesitations, repeated phrases, slow start |

## 5. When finished
1. Turn Airplane mode off.
2. Tell Claude the sessions are done. The timings CSV (`module2_vision/tools/results/session_latency_<date>.csv`) and `observations.csv` are then frozen into this folder and written up (C19, LOG, claims).

## Results

### Run 1 (2026-10-27, commit `d715c73`, before the fixes)
Files: `session_latency_2026-10-27.csv` (copied from `module2_vision/tools/results/`), `observations.csv` (not filled in yet). Whisper large-v3 on CUDA, `OFFLINE_MODE=True` in every row, laptop webcam, `--no-obstacles`. Tester's summary (verbal): "overall it was pretty good", apart from the watch/keys ending (below).

| Session | Heard target | Detection | Finish | First sighting | Arrival | ASR stage* |
|---|---|---|---|---|---|---|
| E1 bottle | bottle | closed-set | arrived | 0.06 s | 15.7 s | 9.8 s |
| E2 phone | cell phone | closed-set | arrived | 10.6 s | 19.8 s | 9.7 s |
| E3 cup | cup | closed-set | arrived | 0.21 s | 5.8 s | 8.9 s |
| E4 watch | watch | open-vocab | **stopped (Q)** | 0.07 s | — | 7.8 s |
| E5 keys | keys | open-vocab | **stopped (Q)** | 0.07 s | — | 8.2 s |
| H1 bottle | bottle | closed-set | arrived | 0.12 s | 31.3 s | 9.0 s |
| H2 phone | cell phone | closed-set | arrived | 0.06 s | 12.1 s | 8.3 s |
| H3 cup | cup | closed-set | arrived | 0.06 s | 9.7 s | 8.2 s |
| H4 watch | watch | open-vocab | **stopped (Q)** | 0.07 s | — | 8.1 s |
| H5 keys | key | open-vocab | **stopped (Q)** | 0.08 s | — | 8.1 s |

\* The ASR stage includes loading Whisper large-v3 (~7–8 s, once per process), so recognition itself was ~0.5–1 s (EXP-08). Other stages: recording 5.24–5.26 s, detector load 2.41–2.63 s, open-vocabulary setup 0.68–0.71 s. "Arrival" counts from the start of the camera loop.

**What it shows:** all 10 voice requests were heard as the right object (10/10, both languages), with replies in the spoken language. All six closed-set sessions ran to `arrived` (5.8–31.3 s).

**Bug 1, watch/keys never end (all four open-vocabulary sessions):** the tester heard "directly in front of you", but the session went on until Q. Diagnosed with `arrival_probe/arrival_probe.py`: per-frame state on the webcam, silent speaker, 25 s per object, the object brought slowly towards the camera (`probe_watch.csv`, `probe_keys.csv`):

| Probe | Frames | Target found (smoothed) | Box area median / p90 / max | Longest "lost" gap |
|---|---|---|---|---|
| watch (worn) | 645 | 578 (90 %) | 2.6 % / 3.4 % / 4.1 % | 62 frames (~3 s) |
| keys (desk) | 651 | 517 (79 %) | 7.0 % / 9.9 % / 11.2 % | 88 frames (~4 s) |

"Reached" required a box of ≥ 22 % of the frame for 5 frames in a row (D-07). Small objects never get there: when brought closer, the open-vocabulary model loses them instead (the "lost" gaps came at the closest point). The arrival message, however, was spoken on the *first* reached frame, so a single stray large box produced "directly in front of you" without ending the session. **Fix (D-20):** (a) the arrival message is spoken only once arrival is confirmed, so message and end always coincide; (b) per-target arrival area `ARRIVAL_AREA_BY_TARGET` = watch 3 %, keys 9 % (the default stays 22 %). Both values lie between the probe's median and maximum, so arrival needs the object closer than its usual position. Each was tuned on a single probe.

**Bug 2, ASR stage 8–10 s:** the Whisper model was loaded after the user spoke, so the first reply waited ~8 s. **Fix:** `assistant.py` loads the speech model before asking ("Loading speech model..."), and the log has a separate `asr_load_s` column. A log file with the old columns is never appended to; a new timestamped file is started instead.

### Re-run of the open-vocabulary sessions after the fixes (2026-10-27 02:27–02:31, commit `5b1c847`)
File: `session_latency_2026-10-27_022725.csv` (new file because of the added `asr_load_s` column). Same setup as run 1.

| Session | Heard target | Finish | First sighting | Arrival | Speech-model load (before prompt) | Recognition |
|---|---|---|---|---|---|---|
| E4 watch (worn) | watch | arrived | 0.08 s | 12.2 s | 8.0 s | 1.31 s |
| E5 keys (desk) | keys | arrived | 0.19 s | 24.3 s | 8.1 s | 1.33 s |
| H4 watch (worn) | watch | arrived | 0.14 s | 17.4 s | 7.7 s | 1.33 s |
| H5 keys (desk) | key | arrived | 0.07 s | 10.3 s | 7.4 s | 1.17 s |

Tester: "both objects are detected successfully". With both fixes, the reply after the request waits only for recognition (1.2–1.3 s), not for the model load.

**Overall (final configuration = closed-set sessions of run 1 + the re-run):** 10/10 targets heard correctly, 10/10 sessions arrived (5.8–31.3 s), replies in the spoken language. `observations.csv` marks what comes from the log and what comes from the tester's summary; the exact words said weren't recorded.

**Network off:** confirmed by the tester for all 14 sessions (Airplane mode + Wi-Fi off, `Test-NetConnection` = False); recorded in `observations.csv`.

## Not part of EXP-09: informal sessions (2026-10-27, 03:03–03:09)
The live log `module2_vision/tools/results/session_latency_2026-10-27_022725.csv` has 4 more rows without a scenario name (commit `932c8b8`). The user said they are most likely their own informal testing after the experiment, so they are **excluded** from the EXP-09 copy and from `table_10`. They ran with the default `ASR_LANGUAGE=auto` (EXP-09 set the language explicitly): 3 of 4 requests were detected as `ur` (Urdu) and replied in English; target bottle in all 4; 2 arrived (35.0 s, 54.3 s), 2 stopped. Exact wording, language and reasons for stopping were not recorded. Used only as an observation in claim C23.

## Caveats (known in advance)
- One tester, one desk, the laptop webcam facing the user; 5 scenarios per language, one attempt each. This shows that the system *runs* offline, not how accurate it is.
- "Arrived" is the box-area heuristic (≥ 22 % of the frame, D-07), not a measured distance.
- Obstacle warnings are off (`--no-obstacles`) because the webcam faces the user at a desk.

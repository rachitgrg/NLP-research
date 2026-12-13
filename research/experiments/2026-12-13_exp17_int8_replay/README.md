# Experiment Summary: `2026-12-13_exp17_int8_replay` (Automated `EXP-17` `tflite_int8` Replay)

Automated, tape-verified end-to-end replay (`module3_edge/edge_pilot/replay_exp17.py`) connecting real `EXP-08` spoken WAV queries (`faster-whisper large-v3` + `spaCy`) to exported `tflite_int8` `r4a` + `EXP-20` (`ExportedFeatureDistance`) over recorded `OwnCheck v1` approach sequences (`2.00 -> 0.30 m`, `--strict-edge`, `--target-conf 0.15`, `--no-obstacles`, silent `ClipPlayer`).

## Replay Configurations & Results

| Run | Speaker | Detector / Head (`tflite_int8`) | Logged | Arrived (Closed-Set) | `strict-edge` Rejected | Med. Sight (s) | Med. Arr. (s) | Arr. Dist (m) | Med. ASR (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `S01_base_int8` | `S01` | Baseline `r4a` + `mix+noise` (`s0`) | `12/12` | `4/8` (`bottle`, `cup` EN+HI) | `4/4` (`keys`, `watch`) | `0.316` | `6.311` | `0.30–0.50` | `1.150` |
| `S02_base_int8` | `S02` | Baseline `r4a` + `mix+noise` (`s0`) | `11/12` (`1` ASR miss) | `3/7` (`cup` HI ASR miss) | `4/4` (`keys`, `watch`) | `0.284` | `4.648` | `0.30–0.50` | `1.133` |
| `S01_qat_v2_int8` | `S01` | `r4a_qat_v2` + `mix+noise` (`s0`) | `12/12` | **`6/8`** (`bottle`, `cup`, **`remote`** EN+HI) | `4/4` (`keys`, `watch`) | `1.297` | `7.374` | `0.30–0.50` | `1.150` |
| `S01_qat_v3_int8` | `S01` | `r4a_qat_v3` + `mix+noise` (`s0`) | `12/12` | **`6/8`** (`bottle`, `cup`, **`remote`** EN+HI) | `4/4` (`keys`, `watch`) | `0.557` | **`4.082`** | `0.30–0.50` | `1.150` |
| `S02_qat_v3_int8` | `S02` | `r4a_qat_v3` + `mix+noise` (`s0`) | `11/12` (`1` ASR miss) | **`5/7`** (`bottle`, `cup` EN, **`remote`** EN+HI) | `4/4` (`keys`, `watch`) | **`0.029`** | **`4.393`** | `0.30–0.50` | `1.133` |

## Key Findings vs. Live `EXP-17` (`2026-12-07`, PyTorch CPU `int8=False`)
1. **True `tflite_int8` + `--strict-edge` exposes real failures hidden by PyTorch `fp32` + `YOLOE` fallback:**
   - Under baseline `r4a` `tflite_int8`, `bottle` and `cup` arrive cleanly (`0.50 m` and `0.30 m`), whereas flat `book` (`S04`/`S10`) and `remote` (`R01`/`R02`) fail to arrive (`not_arrived`), matching `review.md` `M1`/`M2`.
   - `r4a_qat_v2` `tflite_int8` recovers `remote` arrival (`R01`/`R02` at `0.30 m`, lifting closed-set arrivals from `4/8` to `6/8`), while flat `book` still fails arrival.
   - `r4a_qat_v3` `tflite_int8` (`full-Conv QAT`) preserves `6/8` closed-set arrivals on `S01` while cutting `R01`/`R02` arrival time (`8.01 s -> 5.046 / 4.928 s`) and overall median arrival (`7.374 -> 4.082 s`), and lifts unseen-speaker `S02` closed-set arrivals from `3/7` to **`5/7`** (`4.393 s` median).
2. **Real `EXP-08` ASR & clip checks:**
   - `S01` decoded `10/10` WAVs (`5/5` HI auto-tagged `ur` -> `hi` clips, `0` missing clips).
   - `S02` hit `1` real Whisper `auto` mistranscription (`S08` `hi_S02_quiet_p02.wav` -> `"When will you find me?"`, `asr_miss`) and `1` singular-vs-plural clip miss (`S11` `"Where is my key?"` -> `obj_key.wav` missing vs `obj_keys.wav`).
   - All telemetry payloads stayed `31–63 B` (`< 100 B`), with `asr_s` (`1.107–1.935 s`) and `asr_load_s` (`16.311 s`) cleanly logged.

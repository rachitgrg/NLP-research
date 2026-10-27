| Recogniser | Object acc. EN (%) | Object acc. HI (%) | Object acc. all (%) | Hindi clips: detected language | Median latency (s) | Max latency (s) | vs Sarvam: Sarvam-only / Whisper-only correct (exact McNemar) |
|---|---|---|---|---|---|---|---|
| Whisper tiny | 76.7 | 33.3 | 55.0 | 48/60 hi, 1/60 ur | 0.10 | 1.49 | 49 / 0 (p < 0.001) |
| Whisper tiny+hint | 76.7 | 33.3 | 55.0 | given | 0.08 | 1.51 | 49 / 0 (p < 0.001) |
| Whisper base | 83.3 | 55.0 | 69.2 | 51/60 hi, 0/60 ur | 0.15 | 1.37 | 32 / 0 (p < 0.001) |
| Whisper base+hint | 83.3 | 55.0 | 69.2 | given | 0.11 | 0.65 | 32 / 0 (p < 0.001) |
| Whisper small | 88.3 | 81.7 | 85.0 | 53/60 hi, 4/60 ur | 0.27 | 0.81 | 14 / 1 (p < 0.001) |
| Whisper small+hint | 88.3 | 81.7 | 85.0 | given | 0.17 | 0.64 | 14 / 1 (p < 0.001) |
| Whisper medium | 86.7 | 90.0 | 88.3 | 50/60 hi, 8/60 ur | 0.56 | 0.84 | 9 / 0 (p = 0.004) |
| Whisper medium+hint | 86.7 | 90.0 | 88.3 | given | 0.35 | 1.40 | 9 / 0 (p = 0.004) |
| Whisper large-v3 | 91.7 | 90.0 | 90.8 | 36/60 hi, 21/60 ur | 0.92 | 2.22 | 6 / 0 (p = 0.031) |
| Whisper large-v3+hint | 90.0 | 90.0 | 90.0 | given | 0.55 | 1.73 | 7 / 0 (p = 0.016) |
| Sarvam Saaras v3 (cloud) | 95.0 | 96.7 | 95.8 | given | 0.47 | 0.92 | — |

EXP-08 run 1 (2026-10-27): 120 clips = 3 speakers × 20 prompts × {English, Hindi}, quiet room, laptop microphone, one take each.
Whisper: faster-whisper, task translate, on-device, RTX 3050 6 GB (int8_float16), `OFFLINE_MODE=true`. "+hint" = language given; without it Whisper detects the language per clip.
Object accuracy: the parsed object after `normalize_target` equals the gold object. n = 60 per language (≈ ±8 pp 95 % interval at 90 %).
Sarvam: cloud API (network), translate mode; its latency includes the network.
McNemar p-values are uncorrected for multiple comparisons; for the Bonferroni-corrected reading see `claims_and_limitations.md` C21.
Source: `research/experiments/2026-10-23_multilingual_offline_asr/run_2026-10-27/multilingual_*.csv`; script `research/results/scripts/generate_offline_tables.py`.

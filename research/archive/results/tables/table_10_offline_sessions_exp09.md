| Scenario | Spoken | Reply | Target | Detector | Recognition (s) | First sighting (s) | Time to arrival (s) | Finish |
|---|---|---|---|---|---|---|---|---|
| E1_bottle | en | en | bottle | closed-set | 9.82† | 0.06 | 15.7 | arrived |
| E2_phone | en | en | cell phone | closed-set | 9.66† | 10.63 | 19.8 | arrived |
| E3_cup | en | en | cup | closed-set | 8.91† | 0.20 | 5.8 | arrived |
| E4_watch | en | en | watch | open-vocab | 1.31 | 0.07 | 12.2 | arrived |
| E5_keys | en | en | keys | open-vocab | 1.33 | 0.19 | 24.3 | arrived |
| H1_bottle | hi | hi | bottle | closed-set | 9.00† | 0.12 | 31.3 | arrived |
| H2_phone | hi | hi | cell phone | closed-set | 8.30† | 0.06 | 12.1 | arrived |
| H3_cup | hi | hi | cup | closed-set | 8.16† | 0.06 | 9.7 | arrived |
| H4_watch | hi | hi | watch | open-vocab | 1.33 | 0.14 | 17.4 | arrived |
| H5_keys | hi | hi | key | open-vocab | 1.17 | 0.07 | 10.3 | arrived |
| **10/10 arrived** |  |  |  |  | median 1.32 (n = 4) |  | median 14.0 |  |

EXP-09 (2026-10-27): `assistant.py --scenario <id>`, Airplane mode and Wi-Fi off, `OFFLINE_MODE=true`, Whisper large-v3 on CUDA with the language given, laptop webcam, one desk, one tester, `--no-obstacles`.
Final configuration = the 6 closed-set sessions of run 1 + the 4 open-vocabulary sessions re-run after the D-20 arrival fix (commit `5b1c847`). The 4 run-1 open-vocabulary sessions that had to be stopped are reported in the EXP-09 README, not here.
† Run 1 logged recognition including the ~8 s Whisper model load after the user spoke (bug 2, fixed before the re-run); those values are not recognition latency. The median uses the re-run rows only.
First sighting and arrival are measured from the start of the search. Arrival is the box-area heuristic (D-07, D-20), not a measured distance.
Source: `research/experiments/2026-10-27_offline_end_to_end/session_latency_2026-10-27*.csv`; script `research/results/scripts/generate_offline_tables.py`.

**(a) Overall**

| Set | Method | n | MAE m | Median AE m | AbsRel | δ<1.25 | Reach F1 | Bucket acc |
|---|---|---|---|---|---|---|---|---|
| NYU-Edge v1 test, 49 classes, outline boxes | B0 area rule | 2740 | 0.609 | 0.498 | 0.290 | 0.517 | – | 0.516 |
| NYU-Edge v1 test, 49 classes, outline boxes | B2 pinhole prior | 2740 | 1.347 | 0.696 | 0.567 | 0.370 | – | 0.474 |
| NYU-Edge v1 test, 49 classes, outline boxes | ours (no guard) | 2740 | 0.523 | 0.416 | 0.252 | 0.607 | – | 0.591 |
| NYU-Edge v1 test, 49 classes, outline boxes | ours + guard | 2740 | 0.544 | 0.425 | 0.261 | 0.594 | – | 0.578 |
| NYU test, YOLO26n boxes | B0 area rule | 1097 | 0.526 | 0.423 | 0.269 | 0.546 | – | 0.474 |
| NYU test, YOLO26n boxes | B2 pinhole prior | 1097 | 0.979 | 0.590 | 0.444 | 0.383 | – | 0.410 |
| NYU test, YOLO26n boxes | ours (no guard) | 1097 | 0.494 | 0.387 | 0.271 | 0.595 | – | 0.548 |
| NYU test, YOLO26n boxes | ours + guard | 1097 | 0.515 | 0.397 | 0.279 | 0.578 | – | 0.531 |
| OwnCheck v1 (own camera) | B0 area rule | 28 | 0.856 | 0.662 | 1.547 | 0.179 | 0.222 | 0.179 |
| OwnCheck v1 (own camera) | B2 pinhole prior | 28 | 0.681 | 0.447 | 0.754 | 0.179 | 0.571 | 0.321 |
| OwnCheck v1 (own camera) | ours (no guard) | 28 | 0.697 | 0.699 | 1.361 | 0.250 | – | 0.179 |
| OwnCheck v1 (own camera) | ours + guard | 28 | 0.511 | 0.295 | 0.751 | 0.250 | 0.571 | 0.393 |
| OwnCheck without 0.30 m | B0 area rule | 24 | 0.830 | 0.662 | 1.244 | 0.208 | – | 0.208 |
| OwnCheck without 0.30 m | B2 pinhole prior | 24 | 0.766 | 0.508 | 0.781 | 0.167 | 0.286 | 0.250 |
| OwnCheck without 0.30 m | ours (no guard) | 24 | 0.653 | 0.688 | 1.055 | 0.292 | – | 0.208 |
| OwnCheck without 0.30 m | ours + guard | 24 | 0.537 | 0.408 | 0.680 | 0.250 | 0.286 | 0.333 |

**(b) Per distance band**

| Set | Band (m) | Method | n | MAE m |
|---|---|---|---|---|
| nyu_test_outline_49 | 0.45-0.75 | B2 pinhole prior | 4 | 0.733 |
| nyu_test_outline_49 | 0.75-1.25 | B2 pinhole prior | 221 | 0.878 |
| nyu_test_outline_49 | 1.25-2 | B2 pinhole prior | 800 | 0.895 |
| nyu_test_outline_49 | 2-5 | B2 pinhole prior | 1715 | 1.620 |
| nyu_test_outline_49 | 0.45-0.75 | ours + guard | 4 | 0.851 |
| nyu_test_outline_49 | 0.75-1.25 | ours + guard | 221 | 0.704 |
| nyu_test_outline_49 | 1.25-2 | ours + guard | 800 | 0.477 |
| nyu_test_outline_49 | 2-5 | ours + guard | 1715 | 0.554 |
| owncheck | 0.45-0.75 | B2 pinhole prior | 8 | 0.530 |
| owncheck | 0.75-1.25 | B2 pinhole prior | 4 | 1.427 |
| owncheck | 1.25-2 | B2 pinhole prior | 8 | 0.939 |
| owncheck | lt_0.45 | B2 pinhole prior | 8 | 0.202 |
| owncheck | 0.45-0.75 | ours + guard | 8 | 0.563 |
| owncheck | 0.75-1.25 | ours + guard | 4 | 0.716 |
| owncheck | 1.25-2 | ours + guard | 8 | 0.496 |
| owncheck | lt_0.45 | ours + guard | 8 | 0.371 |

**(c) Per class, NYU test (49 classes present)**

| Class | n | MAE B2 | MAE ours + guard |
|---|---|---|---|
| chair | 610 | 2.188 | 0.512 |
| books | 368 | 1.104 | 0.651 |
| book | 296 | 1.090 | 0.531 |
| bottle | 256 | 0.814 | 0.548 |
| sofa | 193 | 0.743 | 0.414 |
| table | 185 | 1.849 | 0.544 |
| bed | 157 | 1.239 | 0.390 |
| cup | 76 | 0.492 | 0.464 |
| sink | 63 | 1.072 | 0.404 |
| stuffed animal | 57 | 0.980 | 0.565 |
| backpack | 49 | 1.722 | 0.432 |
| bowl | 46 | 0.732 | 0.432 |
| person | 31 | 1.024 | 0.478 |
| toilet | 31 | 1.856 | 0.556 |
| plant | 24 | 1.966 | 0.647 |
| remote control | 24 | 0.566 | 0.279 |
| vase | 24 | 1.088 | 0.594 |
| alarm clock | 23 | 0.765 | 0.494 |
| refridgerator | 23 | 1.819 | 1.536 |
| purse | 20 | 0.932 | 0.578 |
| keyboard | 17 | 0.921 | 0.258 |
| monitor | 16 | 0.381 | 0.598 |
| clock | 15 | 1.367 | 0.877 |
| television | 15 | 0.532 | 0.635 |
| microwave | 14 | 0.384 | 0.868 |
| apple | 13 | 0.757 | 0.420 |
| mouse | 13 | 0.546 | 0.415 |
| oven | 11 | 0.897 | 0.567 |
| laptop | 9 | 1.078 | 0.525 |
| banana | 8 | 1.623 | 1.082 |
| toothbrush | 8 | 0.468 | 0.917 |
| bunk bed | 5 | 2.215 | 2.215 |
| knife | 5 | 1.968 | 1.171 |
| baby chair | 4 | 1.117 | 0.628 |
| cell phone | 4 | 5.852 | 1.056 |
| electric toothbrush | 4 | 3.012 | 1.860 |
| spice bottle | 3 | 0.952 | 0.995 |
| suitcase | 3 | 1.068 | 0.706 |
| toaster | 3 | 0.277 | 1.127 |
| luggage | 2 | 0.898 | 0.281 |
| cat | 1 | 0.315 | 0.374 |
| contact lens solution bottle | 1 | 0.819 | 0.462 |
| decorative bowl | 1 | 1.311 | 0.082 |
| dog | 1 | 1.625 | 1.625 |
| fork | 1 | 11.196 | 1.309 |
| grandfather clock | 1 | 1.852 | 0.783 |
| hot dogs | 1 | 0.631 | 1.590 |
| mens tie | 1 | 1.111 | 1.111 |
| plastic bowl | 1 | 1.847 | 0.709 |
| scissor | 1 | 4.969 | 0.706 |
| serving spoon | 1 | 1.260 | 1.171 |
| wine glass | 1 | 1.127 | 2.156 |

**(d) Leave one class out (NYU test)**

| Held-out class | n | MAE B2 | MAE held-out model | MAE full model |
|---|---|---|---|---|
| bed | 162 | 1.269 | 0.629 | 0.394 |
| book | 664 | 1.098 | 0.608 | 0.583 |
| bottle | 260 | 0.816 | 0.561 | 0.554 |
| bowl | 48 | 0.767 | 0.457 | 0.448 |
| chair | 614 | 2.181 | 0.600 | 0.512 |
| clock | 39 | 1.025 | 0.617 | 0.649 |
| couch | 193 | 0.743 | 0.463 | 0.414 |
| cup | 76 | 0.492 | 0.471 | 0.469 |
| dining table | 185 | 1.849 | 0.602 | 0.544 |
| person | 31 | 1.024 | 0.460 | 0.443 |
| potted plant | 24 | 1.966 | 0.582 | 0.639 |
| sink | 63 | 1.072 | 0.348 | 0.323 |
| teddy bear | 57 | 0.980 | 0.548 | 0.544 |
| toilet | 31 | 1.856 | 0.648 | 0.556 |
| tv | 31 | 0.454 | 0.732 | 0.608 |
| vase | 24 | 1.088 | 0.496 | 0.495 |

**(e) Geometry only vs feature-aware head (EXP-20)**

| Set | Method | n | MAE m | AbsRel | δ<1.25 | Reach F1 |
|---|---|---|---|---|---|---|
| NYU test, 49 classes | B2 pinhole | 2740 | 1.347 | 0.567 | 0.370 | – |
| NYU test, 49 classes | geometry only (M5) + guard | 2740 | 0.544 | 0.261 | 0.594 | – |
| NYU test, 49 classes | feat head (pico_r3, s0) + guard | 2740 | 0.463 | 0.216 | 0.661 | – |
| NYU test, 49 classes | feat head (r4a, s0) + guard | 2740 | 0.437 | 0.200 | 0.683 | – |
| NYU test, pico_r3 detections | B2 pinhole | 589 | 0.700 | 0.339 | 0.384 | – |
| NYU test, pico_r3 detections | geometry only (M5) + guard | 589 | 0.481 | 0.261 | 0.611 | – |
| NYU test, pico_r3 detections | feat head (pico_r3, s0) + guard | 589 | 0.403 | 0.217 | 0.679 | – |
| NYU test, r4a detections | B2 pinhole | 900 | 0.930 | 0.430 | 0.386 | – |
| NYU test, r4a detections | geometry only (M5) + guard | 900 | 0.492 | 0.255 | 0.596 | – |
| NYU test, r4a detections | feat head (r4a, s0) + guard | 900 | 0.379 | 0.188 | 0.703 | – |
| OwnCheck v1 | B2 pinhole | 28 | 0.681 | 0.754 | 0.179 | 0.571 |
| OwnCheck v1 | geometry only (M5) + guard | 28 | 0.511 | 0.751 | 0.250 | 0.571 |
| OwnCheck v1 | feat head (pico_r3, s0) + guard | 28 | 0.556 | 0.819 | 0.214 | 0.571 |
| OwnCheck v1 | feat head (r4a, s0) + guard | 28 | 0.422 | 0.630 | 0.250 | 0.571 |
| OwnCheck, all frames | B2 pinhole | 558 | 0.719 | 0.799 | 0.165 | 0.583 |
| OwnCheck, all frames | geometry only (M5) + guard | 558 | 0.501 | 0.771 | 0.262 | 0.583 |
| OwnCheck, all frames | feat head (pico_r3, s0) + guard | 558 | 0.552 | 0.849 | 0.229 | 0.583 |
| OwnCheck, all frames | feat head (r4a, s0) + guard | 558 | 0.412 | 0.644 | 0.262 | 0.583 |

Sources: `distance_eval_2026-11-10_001007.json`, `distance_eval_2026-11-10_001007.csv`, `loco_2026-11-10_001007.csv` (EXP-14), `distance_head_eval_2026-12-07_013121.json`, `distance_head_eval_2026-12-07_190942.json` (EXP-20). Metrics: WORK.md Appendix A. Trained and tested on NYU's Kinect camera and scenes; OwnCheck: 4 objects, one room.

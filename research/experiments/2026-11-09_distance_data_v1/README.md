# EXP-13: frozen data for the distance model (NYU-Edge v1, OwnCheck v1)

**Milestone:** M4 (`paper_notes/WORK.md`). **Date:** 2026-11-09 (frozen 23:5x). **Git:** made on top of `b0411e7`. The code is in the M4 commit.

## How it was produced
- **Script:** `module3_edge/edge_data/freeze_datasets.py` (new). It refuses an existing `v1` folder: a frozen version is never changed, and a fix becomes v2.
- **NYU-Edge v1** → `data/nyu_edge/v1/` (gitignored):
  - **Sources:** `instances.csv`, `excluded_instances.csv`, `camera.json`, `splits.csv` and `nyu_to_edge49.csv` from the M2 build `build_nyu_edge_2026-11-07_235145.json` (`experiments/2026-11-07_nyu_edge_dataset/`).
  - **D-26 applied first:** distance exactly 10.0 m (= `maxDepth`, clipped) → `distance_eq_max_depth`; any other distance > 5.0 m (`NYU_MAX_DISTANCE_M`) → `distance_gt_max`.
  - **Dropped rows** are listed with their reasons in `excluded_instances_v1.csv`, together with the M2 exclusions.
- **OwnCheck v1** → `data/edge_dataset/owncheck/v1/` (gitignored):
  - **Session:** S1, the latest attempt of each placement (`experiments/2026-11-07_owncheck/README.md`).
  - **Ground truth:** reviewed frame-1 boxes (`labels_reviewed_2026-11-09_201132.csv`).
  - **Other frames:** carry unreviewed YOLO26n boxes (`labels_2026-11-09_182642.csv`).
  - **Empty-placement detections:** judged by the rule agreed with the user on 2026-11-09, then by the user's frame-1 review (IoU ≥ 0.5).
- **Size table v2:** `module3_edge/edge_data/class_sizes_nyu_v2.csv`.
  - Same rule as v1 (training split, no border boxes, n ≥ 10), but computed on the frozen `instances_v1.csv`, so D-26 applies to it too.
  - v1 stays unchanged and committed. `SIZE_TABLE_PATH` defaults to v2.
- **Copies here:** `nyu_edge_v1_manifest.json`, `nyu_edge_v1_counts_by_class.csv`, `owncheck_v1_manifest.json`. They include the SHA-256 of every frozen file and a digest over all NYU images and all OwnCheck frames.

## NYU-Edge v1
- **22,897 instances kept.**
  - **D-26 dropped 2,180:** 82 `distance_eq_max_depth` and 2,098 `distance_gt_max`. Mostly wall 518, picture 326, cabinet 140, door 96, chair 67.
  - **M2 exclusions unchanged:** 9,547 with < 50 % valid depth; 440 with mask < 100 px.

| Split | Images | Instances | Distance range | 0.45–0.75 m | 0.75–1.25 | 1.25–2 | 2–5 | In the 49 classes |
|---|---|---|---|---|---|---|---|---|
| train | 673 | 10,591 | 0.72–5.00 m | 6 | 631 | 2,393 | 7,561 | 2,777 |
| val (scene-grouped) | 122 | 1,998 | 0.79–4.99 m | 0 | 129 | 438 | 1,431 | 509 |
| test | 654 | 10,308 | 0.73–5.00 m | 6 | 619 | 2,300 | 7,383 | 2,740 |

- **Within reach (≤ 0.45 m):** no instance at all; 0.45–0.75 m has only 12 in total.
- So close-range behaviour can only be measured on OwnCheck. This is the reason for the close-range guard (M5).
- **Size table v2:** still 24 of the 49 classes have a size.
- **Change vs v1, 49-class rows:** most sizes move by 1–4 % (bottle height 0.1863 → 0.1851 m, book 0.1791 → 0.1759 m; bed width +9.7 %).
- **Unchanged:** cup and remote. Three NYU-name rows (ceiling, decorative platter, thermostat) drop below n = 10 and become "size unknown".

## OwnCheck v1
- **28 object placements, all usable:** 27 automatic boxes accepted, 1 redrawn. 594 object frames, of which the 28 frame-1 boxes (4.7 %) were reviewed. 5 empty placements (104 frames).
- **Distance bands:** ≤ 0.45 m: 8 (0.30 and 0.40 m); 0.45–0.75: 8; 0.75–1.25: 4; 1.25–2: 8 (1.50 and 2.00 m).
- **Empty-placement detections (477):**
  - 303 real objects: bed 104, side-table cup 157, magazine on the bed 42.
  - 163 false alarms: pen holder as `vase` 104, chess board as `book` 59.
  - 3 `person` ignored.
  - 8 unjudged: low-confidence (0.10–0.17) `book` boxes over the magazine in E01, not matched to a frame-1 decision. Reported separately in M6.

## Known issues (carried into M5/M6)
- **0.30 m:** objects are partly outside the frame (user observation), so 0.30 m is reported separately.
- **Hands and person in view:**
  - objects hand-held at 0.30 m;
  - the remote is held in its placements;
  - the person is in view in some frames.
- **Book:** lies flat on a stand made of books.
- **Remote pose:** the NYU size for `remote` (0.058 m high × 0.099 m wide) describes a remote lying flat. In S1 it was held upright, so its height prior will be off (the M5 per-class results will show this).
- **Single setup:** one camera, one room, one session, 4 objects; distances by tape (about ±1 cm, an estimate).

## Conclusion
Both datasets are frozen with manifests. M5 trains on NYU-Edge v1 train, selects on val, and tests on NYU-Edge v1 test plus OwnCheck v1. No claim.

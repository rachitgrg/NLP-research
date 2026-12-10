# TinyReach Dataset Card

Canonical manifests & SHA-256 verification live in [`results/PROVENANCE_2026-12-07.md`](results/PROVENANCE_2026-12-07.md).

## 1. COCO-Edge49 (`EXP-12`, `EXP-15`, `EXP-19`)
- **Train Split (`data/yolo_coco2017train_edge49`):** `96,662` images and `624,524` boxes constructed from COCO `train2014` + (`val2014` \ `val2017`), filtering to `49` indoor `EDGE_CLASSES`, non-crowd, width/height `> 1 px`.
- **Validation Split (`data/yolo_val2017_edge49`):** `5,000` COCO `val2017` images (`26,779` boxes across all `49` classes; background frames kept).
- **Split Hygiene:** Independent image-ID verification confirms **`0`** overlapping COCO IDs between training and `val2017-49`. (Replaces Phase-1 `EXP-03` 15-class holdout leakage documented in `EXP-11` / `C24`.)
- **Known Limitations:** Strong class imbalance; `val2017` is Ultralytics' standard public validation benchmark (stock `yolo26n` may reflect checkpoint/hyperparameter tuning on `val2017`).

## 2. NYU-Edge v1 (`data/nyu_edge/v1/`)
- **Source & Preprocessing:** Raw un-inpainted `rawDepths` from the `1,449` densely labeled frames of NYU Depth V2 (`640x480`, Kinect intrinsics `fx = 518.86`, `fy = 519.47`). Excludes `< 50%` valid mask pixels (`9,547`), `< 100 px` masks (`440`), `10.0 m` clipped maxima (`82`), and `> 5.0 m` objects (`2,098`, Decision `D-26`).
- **Frozen Split Counts (`22,897` instances total):**
  - `train`: `10,591` instances (`673` images, `217` scenes; min depth `0.7198 m`)
  - `val`: `1,998` instances (`122` images, `32` scenes; grouped by scene, `0` scene overlap)
  - `test`: `10,308` instances (`654` images, `215` scenes; min depth `0.7293 m`, `2,740` in `EDGE_CLASSES`, `1,025` at `<= 2.0 m`)
- **Class Mapping & Size Priors (`module3_edge/edge_data/class_sizes_nyu_v2.csv`):**
  - Mapping `894` NYU names to `49` `EDGE_CLASSES` covers `43` classes with instances (`6` absent: `sandwich`, `broccoli`, `carrot`, `pizza`, `donut`, `cake`).
  - `24/49` edge classes meet `n >= 10` non-border-truncated training masks for physical `(H_c, W_c)` priors; remaining `25` fall back to cross-class medians with `size_unknown = 1`.
  - **Protocol Nuance (`rows.py:96-103`):** Outline-box evaluation (`nyu_test_49`) reads granular `name_space="nyu"` sizes (`books`, `alarm clock`, `monitor`, `television`), whereas matched-detector (`nyu_test_r4a`) and `OwnCheck` evaluations use `name_space="edge49"` (`49` pooled classes). In LOCO evaluation (`rigor_checks.py`), non-49 NYU categories stay in training and held-out classes retain their NYU size-table entries.

## 3. OwnCheck v1 (`data/edge_dataset/owncheck/v1/`)
- **Source & Scope:** Single-camera laptop webcam (`640x480`, checkerboard-calibrated `fx = 531.08`, `fy = 530.56`, `rms = 0.133 px`), `1` room, `1` sighted author, `4` objects (`bottle`, `cup`, `book`, `remote`) x `7` tape-measured distances (`0.30..2.00 m`) = `28` object placements (`594` object frames, `558` with YOLO26n boxes) + `5` empty placements (`104` frames).
- **Annotation & Deviations:** Only frame `1` (`28/594 = 4.71%`) was manually reviewed (`27` accepted, `1` redrawn); remaining `530` object frames carry unreviewed YOLO26n boxes. At `0.30 m` (`n = 4`), objects were hand-held and partly cropped (`OwnCheck without 0.30 m`, `n = 24`, also reported); the `book` lay flat and the `remote` stood upright (opposite to NYU `0.058 x 0.099 m` flat remote).

## 4. Bilingual Speech & Pre-Rendered Audio (`module1_audio`, `module3_edge/edge_voice/clips/`)
- **`EXP-08` Speech Set:** `120` quiet-room WAVs (`3` speakers x `20` EN + `20` HI commands, built-in laptop mic, `16 kHz` mono). Covers `10/49` closed-set `EDGE_CLASSES` + `7` open-vocab objects. Local audio stays gitignored; CSV logs are frozen.
- **`edge_voice/clips/`:** `82` EN (`64.4 s`, Microsoft David) + `82` HI (`76.7 s`, Microsoft Hemant) pre-rendered `16 kHz` WAV fragments (`0` missing in `clips_manifest.json`).

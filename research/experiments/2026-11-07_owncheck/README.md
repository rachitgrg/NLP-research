# Own-camera check (OwnCheck, M3)

Own-camera test set for the distance model and the detector: 4 objects (bottle, cup, book, remote) × 7 distances (0.30–2.00 m) + 5 empty placements, recorded with the calibrated laptop webcam. Plan: `paper_notes/WORK.md` M3. Protocol: `PROTOCOL.md`. Camera setup and measurements: `SETUP.md`.

## Session S1 (recorded 2026-11-09, 17:58–18:14, by the user)
- **Script:** `module3_edge/edge_data/record_placements.py --session S1 --camera-height-m 0.26 --surface-height-m 0.12`; schedule from `edge_data/make_schedule.py` (`data/edge_dataset/owncheck/schedule.csv`, 33 rows).
- **Camera:** `module3_edge/edge_calib/camera_0_640x480_2026-11-07.json`, 640 × 480, level 0° (phone app).
- **Data (gitignored, never committed):** `data/edge_dataset/owncheck/S1/<placement>/a<k>/f*.jpg`, log `data/edge_dataset/owncheck/placements.csv`.
- **Counts:** 33 / 33 placements done, **none skipped**; 38 attempts (redone: P01 ×3, P02 ×2, P27 ×2, P28 ×2; the latest attempt counts, older ones are kept); 803 frames (20–22 per attempt); the edge warning (`edge_warning`) never fired.

### Deviations from `PROTOCOL.md` (accepted by the user, 2026-11-09)
Found by Claude on a sample of frames (about 15 of 38 attempts viewed, not every frame). The user decided **not to re-record**: hands and the extra objects were only supports, and the frames are to be used as they are.

1. **Hand-held objects / person in view.** At 0.30 m the bottle, cup and remote were held in the hand (P01, P08, P22 seen). In every remote placement checked, the user holds the remote standing up on the stand through the whole clip (P24, P26 frames 10 and 20, P28). The user's head or body is partly in view in some frames (P19, P21, P28 seen). Consequence: the hand-held distance at 0.30 m is only as exact as the hand position; `person` detections are expected in these frames and are **not** false alarms.
2. **Stand and book.** The stand is a stack of books and notebooks on a wooden board, not a box. The target book lies flat on top of the stack rather than standing upright (P15, P17, P19 seen). So book frames contain several `book` instances. The target is the top book on the stand at the marked distance.
3. **Other objects in view.** The bottle from P01–P07 lies on its side on the bed at about 1.5 m during later placements (P21, P22, P24 seen). A cup, a pen holder and sometimes a bottle stand on the side table at the right edge, **including the empty placements E01–E05**, plus a folded chess board at the left edge. These are not targets.
4. **0.30 m is too close for the frame.** The user found that at 0.30 m the camera view is too small for the objects (as predicted in `PROTOCOL.md` setup step 6: only ±0.136 m around lens height is visible). That is why the objects were held up close. 0.30 m results will be reported separately, as "partly visible by design", and not mixed into the main distance error.

### User's observation during recording (informal, not a measurement)
The live preview (YOLO26n, CPU, in the recorder) **detected every object at every distance except the remote at the far distances** (user's words: "except remote when far"; which distances exactly was not noted). This matches the COCO weakness on remotes (pico-A run 2: remote mAP50 0.005 at 224). The measured detection rates come from `autolabel.py`.

### Consequences for the next M3 steps (autolabel and review)
- **Target box:** in each frame, the target-class box is the one on the stand at the centre line. The highest-confidence box (`WORK.md` M3 step 5) is not enough, because the bed bottle, the side-table cup and bottle, and the stand's books are the same classes. Rule to implement: among the target-class boxes, take the one whose centre is nearest the image's centre column (the cyan line), then confirm it in the frame-1 review.
- **Ignored classes:** `person` (the hand / the user) is not counted as a false alarm in S1.
- **Empty placements:** E01–E05 contain the side-table cup (and pen holder), so a `cup` detection there is a real object, not a false alarm. Count false alarms per class and exclude real objects found in the review (or the side-table region). State this in the results.
- **Book:** distance ground truth is to the flat top book. The review step checks that the chosen box is the top book and not the stand.

## Autolabel, S1 (2026-11-09 18:26)
- **Script:** `module3_edge/edge_data/autolabel.py --session S1` (new). YOLO26n (`module2_vision/weights/yolo26n.pt`) at 640, conf ≥ 0.10, CPU. Target = the target-class box nearest the centre column (cx 328.3 from the calibration); ties within 2 px go to the higher confidence. Empty placements: every detection is counted, except `person`.
- **Output (gitignored):** `data/edge_dataset/owncheck/S1/labels_2026-11-09_182642.csv`, `detections_2026-11-09_182642.csv`, `labels_2026-11-09_182642.json` (weights SHA-256, versions, per-placement counts).
- **Target found (frames with a target-class box / frames):**
  - Bottle, cup and book: every frame at every distance (P01–P21).
  - Remote:

    | Placement | Distance | Frames found |
    |---|---|---|
    | P22 | 0.30 m | 21/21 |
    | P23 | 0.40 m | 21/21 |
    | P24 | 0.50 m | 8/21 |
    | P25 | 0.75 m | 14/21 |
    | P26 | 1.00 m | 18/21 |
    | P27 | 1.50 m | 21/22 |
    | P28 | 2.00 m | 9/21 |

    Remote confidences from 0.50 m on are only 0.11–0.22. This agrees with the user's live observation.
- **Unreviewed:** "found" means a box of the target class near the centre line, not a checked correct box. The book boxes are often the flat stand top (several books in view: up to 10 book boxes per frame).
- **Empty placements E01–E05:** 474 boxes over 104 frames, none of them `person` boxes (3 `person` boxes ignored). Classes:
  - cup 157: the side-table cup, a real object.
  - book 109
  - bed 104: the bed is really there.
  - vase 104: probably the pen holder.

  Which of these are false alarms is decided in the review (frame 1 of each empty placement). The numbers above are not a false-alarm rate.
- **Detector:** the labelling detector is YOLO26n at 640 (the teacher), not pico-A. pico-A results on OwnCheck come in M6.

## Review
`module3_edge/edge_data/review_boxes.py --session S1` (new). For frame 1 of each object placement: A accept, N next candidate, D draw, X unusable. For each detection on frame 1 of an empty placement: F false alarm, O real object. Output: `labels_reviewed_<stamp>.csv` (new file; the labels file is never edited).

**Done by the user, 2026-11-09:** `data/edge_dataset/owncheck/S1/labels_reviewed_2026-11-09_201132.csv` (51 decisions).
- **Object placements:** 28 of 28 usable: 27 automatic boxes accepted and 1 redrawn (P28, remote at 2.00 m, which autolabel missed on frame 1). None unusable. The book boxes accepted at 0.30–0.50 m cover the flat target book on top of the stand.
- **Empty placements (frame 1):** the same scene got different answers in different frames:
  - side-table cup: real in E01, E03 and E05; false alarm in E02 and E04.
  - pen holder detected as `vase`: real in E01; false alarm in E02–E05.

  The answers that were consistent: `bed` always real; `book` at the left edge (the chess board) always a false alarm.
- **Rule agreed with the user (2026-11-09), applied in the analysis and not by editing the review file:**
  - The side-table cup (boxes near x 598–639, y 264–304) and the bed are **real objects**.
  - The pen holder `vase` (x ≈ 498–528) and the chess-board `book` (x 0–138) are **false alarms**.
  - A detection on any frame of E01–E05 is matched to these objects by its position (IoU ≥ 0.5 with the frame-1 box).

## Caveats
One camera, one room, one session, one person, 4 objects; distances by tape (about ±1 cm, an estimate); objects on a stand of books on a bed, hand-held at 0.30 m and for the remote. Not yet labelled; no result yet.

## Frozen
OwnCheck v1 frozen 2026-11-09 (M4): `data/edge_dataset/owncheck/v1/`, manifest copied to `experiments/2026-11-09_distance_data_v1/owncheck_v1_manifest.json` (EXP-13).

# NYU-Edge: distance data from NYU Depth V2 (WORK.md M2, D-25)

**Status: built 2026-11-07, not yet frozen.** Freezing as dataset version `NYU-Edge v1` (manifest, EXP-13) is M4. Until then, a rebuild needs the user's OK (`--force`).

| Field | Value |
|---|---|
| Goal | Object instances with a measured distance to train and test the distance model (M5) and to derive typical object sizes for the pinhole prior, with no hand measuring (D-25). |
| Source | NYU Depth V2 **labelled** set: 1,449 RGB-D images (640 × 480) of indoor scenes, dense per-pixel class and instance labels. Page: https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html (fetched 2026-11-07). |
| Downloads | `data/raw/nyu_depth_v2/` (gitignored, read-only), downloaded 2026-11-07 with the user's approval. Sizes match WORK.md M2. See *Files and hashes*. |
| Scripts | `module3_edge/edge_data/`: `nyu_reader.py` (read-only h5py access, axis order, previews), `nyu_instances.py` (pure-numpy helpers), `build_nyu_edge.py` (images + instances), `nyu_mapping.py` (NYU → EDGE_CLASSES), `build_size_table.py` (size table), `nyu_edge_report.py` (this folder's report). Tests: `module3_edge/tests/test_nyu_edge.py`. |
| Config | `edge_config/config.py` (env-overridable): `NYU_MIN_MASK_AREA_PX=100`, `NYU_MIN_VALID_FRAC=0.5`, `NYU_VAL_FRACTION=0.15`, `NYU_SPLIT_SEED=0`, `SIZE_TABLE_MIN_N=10`. |
| Environment | Windows 11, Python 3.13.1, numpy 2.5.3, h5py 3.16.0, scipy 1.18.1 (both installed 2026-11-07 with the user's approval, pinned in `requirements.txt`), OpenCV 5.0.0. |
| Code version | Built from the working tree on top of `9b81caa` (M1), with the M2 code not yet committed; the M2 commit holds the exact code. |
| Outputs (gitignored) | `data/nyu_edge/`: `images/NNNN.png` (1,449 lossless PNGs, 635,951,522 bytes; NNNN = 1-based NYU index as in `splits.mat`), `instances.csv`, `excluded_instances.csv`, `camera.json`, `splits.csv`, `nyu_class_names.csv`, `nyu_mapping_candidates.csv`, `nyu_to_edge49.csv`, `build_nyu_edge_2026-11-07_235145.json`, `preview/`. |
| Outputs (tracked) | `module3_edge/edge_data/class_sizes_nyu_v1.csv`; this folder: `nyu_edge_report_2026-11-07_235428.json`, `nyu_edge_per_class_2026-11-07_235428.csv`, `nyu_edge_edge49_2026-11-07_235428.csv`, `nyu_edge_distance_hist_2026-11-07_235428.png`. |

## What the dataset page says about the depth data (step 1)
Quoted from the page (fetched 2026-11-07):
- `rawDepths`: "These depth maps capture the depth images after they have been projected onto the RGB image plane but before the missing depth values have been filled in. Additionally, the depth non-linearity from the Kinect device has been removed and the values of each depth image are in meters."
- `depths`: "preprocessed depth maps whose missing values have been filled in" using "the colorization scheme of Levin et al."; "in meters".
- Labelled set: "1449 densely labeled pairs of aligned RGB and depth images". `labels`: "The labels range from 1..C … If a pixel's label value is 0, then that pixel is 'unlabeled'." `names`: "Cx1 cell array of the english names of each class."
- Camera: the toolbox "Contains the camera parameters for the Kinect used to capture the data."
- The page does **not** describe a train/test split; the split comes from `splits.mat` (indoor_seg_sup).

**We use `rawDepths`** (measured, not filled in) and skip pixels without a reading (0). The filled `depths` are used only for the preview.

## File structure (step 2, confirmed)
`nyu_depth_v2_labeled.mat` is MATLAB v7.3 (HDF5, gzip chunks, one image per chunk). h5py shows every axis reversed: `images` (1449, 3, 640, 480) uint8, `depths` / `rawDepths` (1449, 640, 480) float32, `labels` (1449, 640, 480) uint16, `instances` (1449, 640, 480) uint8, `names` (1, 894) cell, `scenes` / `sceneTypes` / `rawRgbFilenames` / `rawDepthFilenames` (1, 1449) cell, `accelData` (4, 1449), `namesToIds` (containers.Map, not readable with h5py; `names` is used instead). Label L (1-based) = `names[L-1]`. Axis order checked on preview images 0 (kitchen_0004) and 700 (bathroom_0033), `data/nyu_edge/preview/`: **the user confirmed on 2026-11-07 that they look right** (upright, not mirrored, depth and labels aligned with the photo).

## Camera (step 3)
`data/nyu_edge/camera.json`, parsed from `toolbox/camera_params.m` (SHA-256 `03ad3755…f660`) as text, not typed by hand: fx 518.858, fy 519.470, cx 325.582, cy 253.736 (RGB, 640 × 480), distortion k1 0.2080, k2 −0.5861, p1 0.00072, p2 0.00105, k3 0.4986, maxDepth 10 m. Valid region from `toolbox/get_projection_mask.m` (`mask(45:471, 41:601)`, MATLAB 1-based) = rows 44–470, columns 40–600 (0-based), 427 × 561, as `crop_image.m` uses it. A box that reaches this region's edge gets the matching `touches_*` flag; `in_crop` = 0 when the box extends outside it. **Not known:** whether the labelled RGB images are already undistorted (the page doesn't say); the size table and prior use fx/fy without undistortion.

## Splits (step 4)
`splits.mat` (`trainNdxs`, `testNdxs`, 1-based): asserted 795 train + 654 test = 1,449, no overlap, together exactly 1…1,449. Validation = scene-grouped 15 % of the training images, seed 0: whole scenes added in shuffled order until ≥ 119.25 images.

| Split | Images | Scenes | Kept instances | 49-class overlap |
|---|---|---|---|---|
| train | 673 | 217 | 11,609 | 2,910 |
| val | 122 | 32 | 2,237 | 544 |
| test | 654 | 215 | 11,231 | 2,850 |
| **all** | 1,449 | 464 | 25,077 | 6,304 |

No scene name appears in both the official train and test splits (`scenes_in_train_and_test` = [] in the build report).

## Instances (step 5)
Instance = unique (label, instance) pair, as in `toolbox/get_instance_masks.m`. Per instance: box from the mask (`x2`, `y2` one past the last pixel), mask area, `distance_m` = median `rawDepth` over mask pixels with a reading, `valid_frac` = share of mask pixels with a reading. **`distance_m` is Kinect depth (Z along the optical axis), not the straight-line range.**

Exclusions (`data/nyu_edge/excluded_instances.csv`, every excluded instance with its reason; 35,064 instances before filtering):

| Reason | train | val | test | total |
|---|---|---|---|---|
| valid fraction < 0.5 | 4,417 | 908 | 4,222 | 9,547 |
| mask area < 100 px | 199 | 70 | 171 | 440 |
| label 0 (unlabelled) | 0 | 0 | 0 | 0 |

Most excluded for missing depth: picture 695, wall 666, chair 604, window 464, ceiling 371, light 353, cabinet 293, table 292, bottle 284 (report JSON). Of the kept instances, 10,855 touch a border and 10,732 extend outside the crop region (flags kept for M4/M5).

## Distances (report JSON, histogram PNG)
| | n | min | median | max | in 0.3–3 m | ≤ 0.45 m |
|---|---|---|---|---|---|---|
| all kept, train | 11,609 | 0.720 | 2.713 | 10.0 | 6,833 | 0 |
| all kept, val | 2,237 | 0.789 | 2.753 | 10.0 | 1,289 | 0 |
| all kept, test | 11,231 | 0.729 | 2.692 | 10.0 | 6,766 | 0 |
| 49-class overlap, train | 2,910 | 0.720 | 2.407 | 8.09 | 1,984 | 0 |
| 49-class overlap, val | 544 | 0.794 | 2.415 | 8.32 | 385 | 0 |
| 49-class overlap, test | 2,850 | 0.729 | 2.382 | 9.625 | 2,003 | 0 |

- **No instance is closer than 0.72 m.** The smallest raw depth reading in a sample of 29 images (every 50th) was 0.713 m, so the data have a near limit of about 0.71 m. Only 12 kept instances are below 0.75 m and 447 below 1.0 m. **Within reach (≤ 0.45 m, `REACH_DISTANCE_M`) and most of the "half a metre" bucket (0.45–0.75 m) cannot be trained or tested on NYU.**
- 82 kept instances have a distance of exactly 10.0 m (= `maxDepth`; clothes 17, wall 16, column 12, door 7, ceiling 5): likely clipped values. Kept in v1 and flagged here; whether to drop them is decided before freezing (M4).

## Class mapping (step 6)
`data/nyu_edge/nyu_to_edge49.csv` (NYU name → EDGE_CLASSES name or blank). 894 NYU names; 32 exact matches filled automatically. Near-match candidates (`nyu_mapping_candidates.csv`, 54 rows) came from a head-noun / plural rule (41) and synonyms or spellings I proposed (13, `nyu_mapping.SUGGESTED`). **The user approved 41 near matches on 2026-11-07** (option "my recommendation"):
- **Approved:** sofa → couch; table → dining table; books → book; plant, ornamental plant → potted plant; stuffed animal → teddy bear; television, monitor → tv; refridgerator (NYU spelling) → refrigerator; remote control → remote; purse → handbag; luggage → suitcase; scissor → scissors; hair dryer → hair drier; alarm clock, grandfather clock → clock; bunk bed → bed; spice / wine / decorative / coke / contact lens solution bottle and "bottle of …" (comet, contact lens solution, hand wash liquid, ketchup, liquid, listerine, perfume, soap) → bottle; plastic / decorative / dog bowl → bowl; baby chair, plastic chair → chair; measuring cup, plastic cup of coffee → cup; electric toothbrush → toothbrush; mens tie → tie; serving spoon → spoon; hot dogs → hot dog.
- **Rejected:** toy apple / bottle / chair / dog / sink (toys, other size); cat bed, dog bed (pet beds); stacked chairs (a stack); hot dogs → dog (wrong); music keyboard (piano); pen cup (pen holder); toaster oven → oven (ambiguous); glass → wine glass (generic glass).
- Result: 73 NYU names → 44 EDGE classes; 43 have at least one kept instance. **No NYU data** for sandwich, broccoli, carrot, pizza, donut, cake (0 kept); cake is mapped but has no kept instance. Per class and split: `nyu_edge_edge49_2026-11-07_235428.csv`.
- Caveats: NYU "table" is any table (desk and coffee table are separate NYU names and stay unmapped); "monitor" → tv follows COCO, whose tv boxes include computer monitors.

## Size table (step 7)
`module3_edge/edge_data/class_sizes_nyu_v1.csv` (tracked; header comment gives script, date, git commit, build report and SHA-256 of `instances.csv` and the mapping). Training split only, distance known, box not touching any border. Real height = box height × distance ÷ fy, width = box width × distance ÷ fx. Median, Q1, Q3, IQR per class, in two name spaces: `nyu` (478 NYU classes with usable rows) and `edge49` (the 49 classes, pooling mapped NYU names). n ≥ 10 → size known.

**24 of 49 EDGE classes have a size:** person, backpack, handbag, bottle, cup, bowl, apple, chair, couch, potted plant, bed, dining table, toilet, tv, mouse, remote, keyboard, microwave, sink, book, clock, vase, teddy bear, toothbrush. Examples (median height × width): bottle 0.186 × 0.075 m (n 310), cup 0.118 × 0.090 m (n 120), mouse 0.059 × 0.093 m (n 13), remote 0.058 × 0.145 m (n 22), book 0.179 × 0.302 m (n 401). **Not enough data (size unknown):** laptop, cell phone and the other 23. For M3, own-check objects must come from the 24.

Caveats on the sizes: box extent × depth is the object's extent projected at its median depth, not its physical height when seen at an angle. "person" (0.65 m tall) reflects partly visible or seated people. "book" is wider than tall because NYU often labels a row of books as one instance.

## Files and hashes
| File | Bytes | SHA-256 |
|---|---|---|
| `nyu_depth_v2_labeled.mat` | 2,972,037,809 | `2d724b0c0ab358aa1ce5df855e5bd14a2279ab7202efe22f32a30d612dcb86aa` |
| `splits.mat` | 2,626 | `6e081404491a8bfba2f066beaa9713ef6046f9007aa5f799f2a350506a580cee` |
| `toolbox_nyu_depth_v2.zip` | 30,990 | `6211b20f78a3b90e111b4e9f8d549acf3cfc298fdcb25164222edb9a994f3e36` |

Download URLs: WORK.md M2. Toolbox extracted to `data/raw/nyu_depth_v2/toolbox/` (32 files, flat); its `.m` files were read as text only, nothing was run. Output files' sizes and SHA-256 are in `nyu_edge_report_2026-11-07_235428.json` (`files`).

## Caveats
- One camera (a Kinect), depth-sensor noise and missing readings (9,547 of 35,064 instances, 27 %, excluded for < 50 % valid depth, mostly shiny, dark or far surfaces).
- Scenes from US homes and offices recorded in 2011–2012 (scene names and types in `splits.csv`).
- Distances 0.72–10 m; nothing within reach (see *Distances*).
- Instance distance = median depth over the mask; for large or slanted objects (tables, beds) it can differ a lot from the depth of the box centre.
- Not frozen yet (M4).

## Reproduce
From `module3_edge/`: `edge_data\nyu_reader.py --preview 0 700`, `edge_data\build_nyu_edge.py` (about 70 s), `edge_data\nyu_mapping.py candidates`, `edge_data\nyu_mapping.py write --approve …` (the 41 pairs above), `edge_data\build_size_table.py`, `edge_data\nyu_edge_report.py --out ..\research\experiments\2026-11-07_nyu_edge_dataset`.

## Frozen
NYU-Edge v1 frozen 2026-11-09 (M4) with D-26 applied: `data/nyu_edge/v1/`, manifest in `experiments/2026-11-09_distance_data_v1/` (EXP-13). Size table v2 built from it.

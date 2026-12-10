# TinyReach: how the project works now (Phase 2)

*Written 2026-11-07. Phase 1 (the offline laptop assistant) is preserved in the backup copy and in git (tag `v1-offline-laptop`).*

## 1. The project in one paragraph
A blind or low-vision person asks for an everyday object by voice, in Hindi or English ("Where is my bottle?"). A camera at chest height looks ahead. A **very small detector** finds the object, our own **distance model** estimates how far away it is, and the system speaks short directions with distance, "Bottle, left, about 1 metre", until the object is within arm's reach. Phase 2 is built and tested on a laptop, but every part we build must fit the memory and compute budget of a **microcontroller-class chip** (a cheap board like those in smart toys or glasses), and we measure that fit. If the mentor approves, the next phase moves it onto a real board.

## 2. Why we changed direction
| What happened | What we learned |
|---|---|
| Phase 0: cloud system (YOLO + Sarvam API) | The mentor said Gemini already does this better. Calling cloud services is not research. |
| Phase 1: fully offline laptop system | Works (10/10 offline sessions reached the object), but every model is pre-built, and it needs a laptop GPU: speech recognition (Whisper large-v3, 1.55 billion parameters, 3.1 GB) takes 7.5 s per request without one. The mentor said: not novel, can't run on a microcontroller, build something of our own, e.g. a distance model. |
| EXP-11 (COCO val2017) | Our fine-tuned 15-class detector is worse than the stock YOLOv8n on all 15 classes (mAP50 0.444 vs 0.496). Fine-tuning gave nothing. |
| Phase 1 bug D-20 | "Arrived" was judged by how much of the screen the object covers. A watch never covers 22 %, so we hand-tuned a size per object. **Screen size is not distance.** This is the problem our distance model solves. |

"Offline" stays true (a small chip has no internet anyway) but it is no longer the selling point. **The selling point is our own small model that estimates distance, and proof that it fits a chip.**

## 3. Old vs new at a glance
| Part | Phase 1 (old) | Phase 2 (new) | Built by us? |
|---|---|---|---|
| Speech → text | Whisper large-v3 on the laptop GPU | **Same** (kept; not the research focus) | No |
| Understanding the request | spaCy rule parser | **Same** | No (existing code) |
| Common-object detector | YOLOv8n fine-tuned on 15 classes, 640 px (3.14 M params, 8.77 GFLOPs) | **pico-A**, a scaled-down YOLO26 trained by us on **49 indoor COCO classes**, 224 px (≈0.42 M params, ≈0.20 GFLOPs, ~0.4 MB at int8), compared with YOLO26n, SSDLite and Faster R-CNN | **Yes** |
| Rare objects (keys, watch, glasses) | YOLOE-26s + 254 MB text encoder | YOLOE-26s exported with a fixed word list (no text encoder), laptop profile and data-labelling teacher | No (we export it) |
| "How far is it?" | Not measured; box area ≥ 22 % = arrived | **Distance model**: physics formula + small learned correction (a few thousand parameters) | **Yes** |
| Arrival | Box area per object (hand-tuned) | Estimated distance ≤ 0.45 m for 5 frames in a row | **Yes** |
| Spoken reply | "Bottle, left." Windows voice, live | "Bottle, left, about 1 metre." **Prerecorded voice clips** (a chip can only play clips) | **Yes** |
| Camera | Laptop webcam facing the user | Camera at chest/table height facing forward, fixed and calibrated | Setup |
| Evidence | One tester, one desk | Distance tested on a public benchmark with depth-camera distances (NYU Depth V2) plus a short check on our own camera; a 4-model comparison; a chip-fit report; a pilot with blindfolded volunteers | **Yes** |

## 4. What happens in one session (new flow)
```
"मेरी बोतल कहाँ है?"
   │
Microphone (5 s) ─► Whisper large-v3 ─► "Where is my bottle?" ─► spaCy parser ─► target = bottle
                                                                                     │
Camera (fixed, calibrated) ─► detector (pico-A or YOLO26n, 224–320 px) ─► box of the bottle
                                                                                     │
                       smoothing (found after 2 of 5 frames, 0.5 s hold; unchanged from phase 1)
                                                                                     │
           ┌─────────────── distance model (ours) ◄──────────────────────────────────┤
           │  1. physics guess: distance = focal length × real height ÷ box height   │
           │  2. small network corrects the guess (tilt, cut-off boxes, size spread) │
           ▼                                                                         ▼
     distance ≈ 1.1 m                                    direction from box position (5 zones)
           └──────────────► guidance message {object, zone, distance} ◄──────────────┘
                                              │   (the "device ↔ phone" boundary)
                                              ▼
                     voice clips: "बोतल" + "बाईं ओर" + "लगभग एक मीटर"
                                              │
                      repeats as the user moves; ends when distance ≤ 0.45 m
                      for 5 frames ("within reach"), or after 60 s without a sighting
```
1. **Listen:** the user speaks for 5 s. Whisper translates Hindi/English speech to English text.
2. **Understand:** the parser picks the object word; synonyms are mapped (phone → cell phone, चाबी → key).
3. **Look:** each camera frame goes to the detector, which returns boxes `{class_name, class_id, confidence, bbox}`.
4. **Smooth:** the target counts as found after 2 hits in 5 frames, and short gaps are bridged (as in phase 1).
5. **Direction:** the box centre's horizontal position gives one of 5 zones (far left … far right).
6. **Distance (new):** the distance model turns the box (plus the object's typical size and the camera's focal length) into metres.
7. **Speak (new):** the message is assembled from prerecorded clips in the user's language. The distance is rounded to a spoken bucket (within reach, about half a metre, 1, 1.5, 2, 3 metres) so the wording doesn't flicker.
8. **Arrive (new):** distance ≤ 0.45 m (arm's reach) for 5 frames → "Bottle, within reach" → the session ends.

## 5. The models
| Role | Model | Parameters | Compute (GFLOPs) | Size | Notes |
|---|---|---|---|---|---|
| Speech | Whisper large-v3 (faster-whisper) | 1.55 B | – | 3.1 GB | Laptop GPU; kept from phase 1 |
| Parser | spaCy `en_core_web_sm` rules | – | – | ~12 MB | Kept |
| **Our detector** | **pico-A** (YOLO26 design scaled to depth 0.33, width 0.125, max channels 512), 49 indoor classes | **≈0.42 M** | **≈0.20 at 224 px** | ~0.4 MB int8 | Trained by us from scratch |
| Small YOLO | YOLO26n (stock, COCO-80) | 2.57 M | 0.75 at 224 / 6.24 at 640 | ~2.6 MB int8 | Reference "nano YOLO" |
| Small YOLO (older) | YOLOv8n (stock) | 3.16 M | 8.86 at 640 | – | EXP-11 reference |
| Small SSD | SSDLite320-MobileNetV3 (torchvision) | 3.44 M | 0.58 at 320 | 13.4 MB fp32 | The SSD made for phones and chips |
| Heavy reference | Faster R-CNN ResNet50-FPN v2 (torchvision) | 43.7 M | 280 | 167 MB | Accuracy ceiling; not deployable on a chip |
| Rare objects | YOLOE-26s, text prompt, fixed word list | 15.3 M | 41 at 640 | 31 MB | Laptop only; also labels our dataset |
| **Distance** | **Our distance model** (physics formula + 2-layer network) | **~2–5 K** | tiny | **< 50 KB** | Built by us |

(GFLOPs: billions of arithmetic operations per image. Parameter and GFLOP counts for the YOLO models were measured in this repo; the torchvision numbers are from torchvision's published metadata.)

## 6. The parts we build ourselves

### 6.1 Distance model (the main contribution)
**Step 1, physics (the "pinhole" formula).** A camera shrinks things with distance in a fixed way:
`distance ≈ focal_length_px × real_height_m ÷ box_height_px`.
Example: focal length 600 px, a bottle 0.25 m tall, box 150 px tall → 600 × 0.25 ÷ 150 = **1.0 m**. The focal length comes from the camera's calibration (published for the NYU camera; measured once with a checkerboard for our webcam). The real height comes from a size table of typical sizes per object type. We don't measure objects by hand: the table is computed from the NYU training data itself (real height = box height × measured distance ÷ focal length, median per object type).

**Step 2, learned correction.** The formula goes wrong when the object is tilted or lying down, cut off at the frame edge, or not the "typical" size, and when the detector's box is loose. A small neural network (2 layers × 32 neurons) looks at the box (position, width, height, shape, whether it touches the frame edge), the object type, the detector's confidence and the physics guess, and predicts **how wrong the physics guess is** (a correction factor). Final distance = physics guess × correction.

**Why this design:** it stays accurate with little data (the physics does most of the work), it's explainable, and it's tiny enough for any chip. It differs from Dist-YOLO (2022), which learns distance end to end inside the detector, from known-size methods that use only the formula, and from depth networks that predict a full depth image.

**Compared against:** (a) phase 1's box-area rule, (b) the physics formula alone, (c) our model, (d) optional: Depth Anything V2 (a large depth model) as an upper reference.

**Measured by:** average error in cm, error as % of the distance, accuracy of the "within reach?" yes/no decision, and errors per distance band and per object.

**Does more training data make the model bigger?** No. A model's size is fixed by its design (number of layers and neurons), not by how many examples it learns from. Training on thousands of NYU objects changes the numbers inside the model, not how many there are: the distance model stays a few thousand parameters (< 50 KB), and the detector isn't trained on NYU at all.

### 6.2 pico-A, our tiny detector
The YOLO26 design shrunk about 6× (≈0.42 M params), trained by us from scratch at 224 px on **49 indoor COCO classes**: all 80 COCO classes minus vehicles, street objects (traffic light, bench, …), farm and wild animals, and outdoor sports. The training data is built directly from the COCO 2014 training annotations already on disk, and the model is checked on the clean COCO val2017 set (no image overlap with the training images). Smaller input and fewer channels make it about 45× cheaper than phase 1's detector.

**Why 49 and not 15 or 80:** the number of classes barely changes the model's size (measured: 15 classes 0.387 M params, 49 classes ≈0.415 M, 80 classes 0.475 M). The real cost of more classes is that each class gets a little less of a tiny model's learning capacity, so classes that never matter indoors (cars, giraffes, skis) are left out.

**The 49 classes:** person, cat, dog, backpack, umbrella, handbag, tie, suitcase, bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, chair, couch, potted plant, bed, dining table, toilet, tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush.

Expect lower accuracy than bigger detectors; the question is whether it is good enough for guidance at 0.3–3 m.

### 6.3 Data for the distance model
**Main data: NYU Depth V2 (public benchmark).** 1,449 indoor photos (homes, offices, kitchens, bedrooms; 640×480) taken with a Kinect depth camera.
- **Distances:** every pixel has a distance measured by the depth camera. An object's distance = the median measured distance inside its outline. We use the camera's raw measurements, not the gap-filled version, so no value is guessed.
- **Boxes:** every object was outlined by hand by the dataset's authors, with a name and an instance number (cup1, cup2, …). Each outline becomes a box; no labelling by us.
- **Split:** the dataset's official split, 795 training and 654 test photos from different scenes, so the test is honest and comparable with other papers.
- **Camera:** the published calibration of the NYU camera (`camera_params.m` in the official toolbox).
- **Objects:** all labelled object types are used for training (more variety helps the correction network). Results are reported for all objects and separately for the types in our 49 classes (e.g. bottle, cup, book, chair, laptop, tv).
- **Version:** frozen as "NYU-Edge v1" with a manifest, so every number can be traced.

**Our own camera check (about 30 minutes).** NYU used a different camera than our webcam, so we check that the model still works on ours: 4 everyday objects (e.g. bottle, cup, phone, book) × 5 tape-measured distances (50, 75, 100, 150, 200 cm), straight in front of the calibrated laptop camera, plus 5 empty shots. That's 20 placements, about 10 frames each. Boxes come from the detector and are checked by eye (20 frames, a few minutes).

**What this replaces:** the earlier plan of recording 12 objects × 8 distances in two rooms (about 860 placements, 5 hours) and measuring every object with a ruler.

### 6.4 Chip-fit report
- **Conversion:** each model is converted to a standard file format (ONNX) and shrunk to 8-bit numbers (int8).
- **Measured per model:** file size, parameters, compute, largest working-memory block, speed on one laptop CPU core, and accuracy lost by the int8 conversion.
- **Comparison:** against published budgets of real boards (e.g. ESP32-S3: 512 KB fast memory, 8 MB extra memory, 8–16 MB storage).
- **What it is not:** no board is used yet; this is a measured fit check, not on-chip timing.

### 6.5 Voice clips
All spoken fragments (object names, directions, distance buckets, status messages) in English and Hindi are recorded once from the Windows voices into small WAV files and played back in sequence. A microcontroller can do exactly this.

### 6.6 Device / phone split
The code is split into a "device" side (camera → detector → distance → guidance message) and a "speaker" side (speech recognition, clip playback). They exchange tiny messages, e.g. `{"obj":"bottle","zone":"left","dist_m":1.1,"conf":0.82}`. On the laptop this is a function call; later it can be a Bluetooth link between a chip and a phone.

### 6.7 Objects outside the 49 classes
| Where | What happens |
|---|---|
| Laptop (now) | The open-vocabulary model YOLOE takes the object's name as text and searches for it (as in phase 1; "keys" is searched as "bunch of keys"). If the object's typical size is in the size table, the distance model gives a distance; if not, the system gives direction only ("Wallet, left.") and says no distance. |
| Chip (next phase) | YOLOE is too big for a chip (15 M params + text encoder). Instead, a short list of important personal objects (keys, watch, glasses, wallet, medicine, charger) is added to pico-A as extra classes, trained on images labelled automatically by YOLOE (the teacher) and checked by hand. Each extra class adds only about 0.001–0.002 M parameters. |
| Anything else | The system says it can't search for that object yet, and logs the request, so we learn which objects users actually ask for. |

## 7. The four-model comparison
| # | Model | Why it's in the comparison |
|---|---|---|
| 1 | **pico-A (ours)** | The model we propose for chips |
| 2 | **YOLO26n** (+ YOLOv8n) | The standard "nano YOLO" |
| 3 | **SSDLite320-MobileNetV3** | The classic phone/chip detector family (SSD) |
| 4 | **Faster R-CNN ResNet50-FPN v2** | Heavy, accurate two-stage reference |
| (ref) | Phase 1 fine-tuned YOLOv8n | Shows where we started |

- **Test sets:** COCO val2017 restricted to the 49 classes (5,000 images, a standard benchmark); the same images restricted to the 15 phase-1 classes, so the phase-1 model can be included; and the NYU Depth V2 test photos (detection rate by distance, and distance error when each detector's boxes feed our distance model).
- **Same rules for all:** same images, same classes, one evaluation script, same speed-measurement method (one CPU core, batch 1, median of 50 runs).
- **Reported:** accuracy (mAP50, mAP50-95, recall at the app's threshold), params, GFLOPs, file size (fp32 and int8 where possible), CPU and GPU speed, and the **distance error when each detector's boxes feed our distance model**.
- **Caveats:** the stock models were trained on more data (COCO 2017 train, 118 K images, 80 classes) than pico-A (COCO 2014 train only, 49 classes, from scratch), and Faster R-CNN is not meant for chips.

## 8. Testing with people (pilot)
- **Participants:** 4–6 blindfolded sighted classmates.
- **Conditions:** A = direction only with the old box-area arrival; B = direction + spoken distance + distance arrival. Same detector in both, so only the distance part differs.
- **Order:** counterbalanced (A-B-B-A).
- **Trials:** 3 objects per condition, positions from a prepared random sheet.
- **Measured:** time to find, success within 60 s, number of wrong reaches, and a 1–5 rating.
- **Status:** a pilot only. Blindfolded sighted people are not blind users; a study with visually impaired participants is the next phase.

## 9. What we will and will not claim
**Will claim (with numbers from our files):** distance error of our model vs the box-area rule and the physics formula on the NYU Depth V2 test split (scenes not seen in training), and on our own camera check (labelled as a small check: 4 objects, 5 distances); the size/accuracy/speed trade-off of 4 detector families; the measured chip-fit numbers (size, compute, int8 accuracy, single-core speed); pilot results labelled as a pilot.

**Will not claim:** running on a real microcontroller (not tested yet); benefit for blind users (no study with them yet); speech running on a chip (speech is unchanged, laptop GPU); accuracy for objects or rooms we didn't test; detecting objects outside the 49 classes on a chip; "first" anything.

## 10. Timeline
| Day | Milestone |
|---|---|
| 0 | M0: clean the project, merge the unmerged branch, new branch `feature/tinyreach` |
| 1 | M1: new `module3_edge/` folder, camera calibration, object size table, build the 49-class training data, start pico-A training |
| 2 | M2: prepare NYU Depth V2 (objects, boxes, distances, size table) |
| 3 | M3: own-camera check (30-minute recording, 4 objects) |
| 4 | M4: freeze the data, dataset report, start the distance model features |
| 5 | M5: distance model and its baselines |
| 6 | M6: four-model detector comparison |
| 7 | M7: chip-fit report (int8 export) |
| 8 | M8: plug everything into the assistant (edge profile, distance speech, voice clips) |
| 9 | M9: end-to-end sessions and the blindfolded pilot |
| 10 | M10: research record, tables, figures, mentor summary |

## 11. Glossary
- **Parameters:** the numbers a model learned; more parameters means a bigger file.
- **GFLOPs:** billions of calculations per image; more means slower.
- **int8:** storing each number in 1 byte instead of 4; about 4× smaller, usually slightly less accurate.
- **mAP50 / mAP50-95:** standard detector accuracy scores (0–1); higher is better.
- **Focal length (px):** how strongly the camera magnifies, found by calibration.
- **Teacher model:** a bigger model whose outputs are used as labels to train or check a smaller one.
- **ONNX:** a standard file format for models that many devices can run.
- **Held-out scenes:** photos from rooms never used for training, only for the final test (NYU's official test split).
- **Depth camera:** a camera that measures the distance of every pixel (here Microsoft Kinect); its readings are the "true distance" for training and testing.
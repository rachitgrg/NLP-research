# Design decisions

One entry per decision: what was decided, why, the evidence, and the date. If a decision changes, mark the old entry **Superseded by D-xx** and add a new one; don't edit history away. "Rationale not recorded" means the reason was never written down. Please fill it in, don't guess.

| ID | Decision | Date | Status |
|---|---|---|---|
| D-01 | Sarvam Saaras v3 as the runtime speech recogniser | 2026-09-16 | **Superseded by D-15** (2026-10-23) |
| D-02 | Rule-based spaCy parser with dependency-based object choice | 2026-09-16 | Active |
| D-03 | Detector restricted to 15 indoor COCO classes | 2026-10-14 | Active |
| D-04 | Detector split: image-level 80/20 of COCO train2014, seed 42, val ≤ 3,000 | 2026-10-14 | Active (known leakage, see D-04) |
| D-05 | Fine-tuned 15-class model is the app default | 2026-10-20 | Kept for the 2026-10-28 evaluation demo (user); to be replaced by stock YOLOv8n afterwards (EXP-11) |
| D-06 | Target-specific threshold 0.25 + temporal smoothing | 2026-10-20 | Active |
| D-07 | Guidance: 5 image-space zones; "reached" = box ≥ 22 % of frame | 2026-10-09 | Active (heuristic); arrival area per target since D-20 |
| D-08 | Scope: closed-set detection now; no referring-expression grounding yet | 2026-10-20 | Active |
| D-09 | RefCOCO: use one split scheme only | 2026-10-21 | **Open** |
| D-10 | Speech output via Windows SAPI (comtypes), pyttsx3 elsewhere | 2026-10-20 | Active |
| D-11 | Supported targets = classes of the loaded model | 2026-10-20 | Active |
| D-12 | One environment (root `.venv`) and one repository layout | 2026-10-21 | Active |
| D-13 | Open-vocabulary fallback: YOLOE-26s text prompt, alongside the closed-set model | 2026-10-23 | Active |
| D-14 | Prompt map: "keys"/"key" → model prompt `bunch of keys` | 2026-10-23 | Active (approved by the user 2026-10-23) |
| D-15 | On-device speech recognition (faster-whisper, translate) replaces Sarvam; Sarvam opt-in and paper baseline | 2026-10-23 | Active; model size decided 2026-10-27: large-v3 + language hint (EXP-08 run 1) |
| D-16 | Fully offline by default (project USP); laptop prototype for the paper, phone/glasses later | 2026-10-23 | Offline-by-default still active; **"offline as the USP" framing superseded by D-22** (2026-11-07) |
| D-17 | Spoken replies in the user's language: phrase table + installed voice, else English | 2026-10-23 | Active; Hindi table reviewed and Hindi voice working 2026-10-27; Urdu → Hindi since D-21 |
| D-18 | Paper scope: evaluate Hindi and English only; Sarvam baseline only within its free credit | 2026-10-25 | Active (user direction) |
| D-19 | EXP-08 evaluated in a quiet room only; noisy condition dropped | 2026-10-27 | Active (user direction) |
| D-20 | Arrival area per target (watch 3 %, keys 9 %, else 22 %); arrival spoken only when confirmed | 2026-10-27 | Active (heuristic, one probe per object) |
| D-21 | A request detected as Urdu gets Hindi replies | 2026-10-27 | Active (user direction) |
| D-22 | Phase 2 (TinyReach): tiny detector + own distance model under a microcontroller budget; laptop build first; speech unchanged; cloud rejected | 2026-11-07 | Active (user direction, after mentor review) |
| D-23 | Phase-1 cleanup scope (M0): deletion groups A–J | 2026-11-07 | Done (user approved) |
| D-24 | pico-A class set = `EDGE_CLASSES` (49 indoor COCO classes) | 2026-11-07 | Active (plan WORK.md M1) |
| D-25 | Distance data = NYU Depth V2 (public, depth-camera distances, official split) + a 30-minute own-camera check | 2026-11-07 | Active (user direction); NYU part built in M2 |
| D-26 | NYU-Edge distance filter: drop instances at 10.0 m (clipped) and beyond 5.0 m | 2026-11-08 | Active (user decision); applied in NYU-Edge v1 (M4, 2026-11-09: 2,180 instances dropped) |
| D-27 | Chip budget: every on-device model must fit both ESP32-S3 (512 KB SRAM + PSRAM) and Grove Vision AI V2 (2.5 MB SRAM, no PSRAM) | 2026-11-09 | **Superseded by D-31** (2026-11-12) |
| D-28 | Optional online mode: when a connection is available, requests go to the strongest available model; otherwise the on-device models | 2026-11-09 | **Deferred / out of scope for TinyReach v2** (cloud fallback unimplemented in `edge_runtime`; all Phase 2 results offline) |
| D-29 | Arrival by estimated distance (≤ 0.45 m, learned distance + close-range guard `"prior"`) replaces the area rule of D-07/D-20 | 2026-11-10 | **Resolved (code + offline verified 2026-12-07)**: wired into `edge_config`/`edge_runtime` with `r4a` + `EXP-20` feature head; live desk confirmation in `EXP-17` |
| D-30 | Default detector for the edge profile | 2026-12-07 | **Resolved (`r4a_320` + `EXP-20` feature head as primary accuracy configuration; `pico_r3` as 18.7 FPS latency alternative)** |
| D-31 | Target one board, the better one for vision: Grove Vision AI V2 (Ethos-U55 NPU); the detector may grow to what fits it; keep improving pico-A, no own-photo data | 2026-11-12 | Active (user decisions 2026-11-12: Grove V2 confirmed; latency target ≥ 5 FPS, ≤ 200 ms per frame); fit numbers measured with Vela in M7 |

---

### D-01 · Sarvam Saaras v3 for speech recognition
- **Superseded by D-15 (2026-10-23):** the app is offline by default. Sarvam remains an opt-in backend and the cloud reference in EXP-08.
- **Decision:** the app uses Sarvam Saaras v3 (`mode="translate"`, automatic language detection), so any supported language arrives as English text. faster-whisper stays for evaluation and as a possible offline fallback.
- **Why:** it had the lowest WER in the pilot (2.0 % vs 4.5 % for Whisper Tiny and 6.5 % for Whisper Base), and speech-to-English translation happens in one call.
- **Trade-off:** it needs internet, and its latency includes the network (0.56 s mean vs 0.44 s for Whisper Tiny).
- **Evidence:** `experiments/2026-09-16_asr_benchmark/`. Hindi → correct target was checked manually in `experiments/2026-10-20_manual_hardware_test/`.

### D-02 · Rule-based parser
- **Decision:** spaCy `en_core_web_sm` rules extract intent, object and attributes. The object is the noun with an `nsubj`/`dobj`/`ROOT` dependency, not the last noun.
- **Why:** with the last-noun rule, "Where is my phone on the table?" gave `table` (`experiments/2026-09-16_asr_benchmark/STAGE_1_RESEARCH_AUDIT.md` §2.1).
- **Limits:** it picks one object and doesn't handle conjunctions. Attributes are extracted but not yet used downstream.

### D-03 · 15 detector classes
- **Decision:** person, chair, dining table, couch, bed (obstacles); bottle, cup, bowl, laptop, cell phone, book, tv, backpack, umbrella, suitcase (find targets). Source: `module2_vision/training/train.py` `TARGET_CLASSES`.
- **Why (as recorded in code comments):** these are indoor assistive-navigation objects; "cell phone" is marked critical for blind users. *Why these 15 and not, e.g., remote, clock, keyboard, handbag: rationale not recorded.*
- **Cost:** 65 COCO classes are dropped, including some useful ones (`PROJECT_AUDIT.md` §6).

### D-04 · Detector train/val split
- **Decision:** an image-level 80/20 split of the train2014 images that contain the 15 classes (`RANDOM_SEED = 42`). Val is capped at 3,000 images because the full val set (~11,700) caused a numpy memory error in `ap_per_class` (`train.py` comment). The Ultralytics training seed is `0`.
- **Known problem:** the pretrained base saw COCO train2017 ⊃ train2014, so val is probably not held out. See `experiments/2026-10-20_yolov8n_15class_finetune/` caveat 1.

### D-05 · Fine-tuned model as default
- **Decision:** `module2_vision/training/runs/train/weights/best.pt` is the default `YOLO_MODEL_PATH`.
- **Why:** in desk trials it found the bottle more often than stock `yolov8n.pt` in both face-occlusion scenes (48.2 % vs 27.5 %, 86.5 % vs 81.4 % found) (`experiments/2026-10-20_desk_detection_trials/`).
- **Pending:** a clean comparison on COCO val2017 (roadmap R2). If stock wins there, revisit, since its 80-class vocabulary is worth more.
- **Update 2026-10-27 (EXP-11):** stock wins on val2017: mAP50 0.496 vs 0.444, ahead on all 15 classes, same speed (`experiments/2026-10-27_detector_baseline_val2017/`). The decision must be revisited; the default has not been changed (waiting for the user).
- **Update 2026-10-27 (user direction):** the fine-tuned model stays the default on `main` for the faculty evaluation on 2026-10-28, which asks for the project's own trained model. After the evaluation, switch the app to stock `yolov8n.pt` on a branch, re-check at the desk, and use the more accurate model for the paper. The paper reports EXP-11 either way: fine-tuning to 15 classes lowered accuracy.

### D-06 · Threshold and smoothing
- **Decision:** the requested class is accepted from confidence 0.25 (others stay at 0.40). The target counts as found after 2 hits in 5 frames and is held for 0.5 s (`module2_vision/config/config.py`, `matching/temporal_filter.py`).
- **Why:** at 0.40 the bottle flickered (≈ 70 % of frames near a person). With the new pipeline, lost events dropped from 22 → 0 at 2 m and from 9 → 0 with a person behind, with no false positives (`experiments/2026-10-20_desk_detection_trials/`).

### D-07 · Spatial guidance
- **Decision:** 5 horizontal zones from the box centre x (boundaries at 20/40/60/80 % of width). "Reached" = box area ≥ 22 % of the frame, confirmed over 5 frames; the same threshold applies to every class.
- **Why:** the simplest cue that works without depth. **Not measured.** Left/right is correct only if the camera faces the user's direction. Don't claim distance accuracy.

### D-08 · Scope: detection, not grounding
- **Decision:** the current system is a closed-set detector plus a rule parser. RefCOCO is used for EDA only. "The red bottle on the left" is not resolved, because attributes are ignored.
- **Why:** this is what's built. A detector returns every instance of fixed classes; grounding needs a text-conditioned model (`PROJECT_AUDIT.md` §6). Roadmap R3 (open vocabulary) and R6 (attribute-aware selection) are the next steps.
- **Paper implication:** don't describe the current results as audio-visual grounding.

### D-09 · RefCOCO split scheme (open)
- **Finding (2026-10-21):** the UNC and Google files cover the same 50,000 objects and expressions, and the processed CSV holds each expression twice (`dataset/README.md`).
- **Decision needed before any RefCOCO experiment:** use UNC (testA/testB, the common benchmark choice) or Google, never both. Stage-1 counts should be reported as 133,784 unique expressions.

### D-10 · Speech output engine
- **Decision:** Windows uses SAPI5 directly via comtypes (synchronous); other platforms use pyttsx3 with a fresh engine per utterance. Each message is preceded by 250 ms of silence. Rate is 220 wpm. An identical message repeats only after 4 s.
- **Why:** a reused pyttsx3 engine in a worker thread spoke only once; later calls returned in 0.07 s with no sound. Bluetooth headsets clipped the first word (`PROJECT_AUDIT.md` §5 #8; commits `2cb24a6`, `f410694`).

### D-11 · Supported targets come from the model
- **Decision:** the target check uses `detector.class_names` of the loaded model, not the COCO-80 list.
- **Why:** with the 15-class model, "clock" passed the COCO-80 check and was searched for forever (`PROJECT_AUDIT.md` §5 #4).

### D-12 · Environment and layout
- **Decision (2026-10-20):** one root `.venv` with voice and vision dependencies and CUDA torch.
- **Decision (2026-10-21):** layout `module1_audio/` (all sound: ASR, parser, TTS), `module2_vision/` (detection, guidance, training, notebooks), `research/` (paper source of truth), and a gitignored `data/` at the root with a `DATA_DIR` override.
  - Data sits at the root because both modules and the notebooks use it, raw data stays separate from processed data, and nothing large can be committed by accident.
- **Interface kept:** detection dict `{"class_name", "class_id", "confidence", "bbox": [x1, y1, x2, y2]}` (pixels).

### D-13 · Open-vocabulary fallback
- **Decision (2026-10-23, after EXP-06 Part B):** targets outside the closed-set classes are searched with **YOLOE-26s with text prompts** (`yoloe-26s-seg.pt` + MobileCLIP2-B), run together with the closed-set model (`HybridDetector`), which keeps providing people and furniture for obstacle warnings. Confidence threshold 0.25 (as for closed-set targets). Configurable: `OPEN_VOCAB_ENABLED`, `OPEN_VOCAB_MODEL_PATH`, `OPEN_VOCAB_CONFIDENCE_THRESHOLD`.
- **Why:** on the same recorded frames it found a worn watch in 99.7 % of frames vs 76.4 % (prompt-free YOLOE) and 18.3 % (YOLO-World), tied on slippers (99.7 %), with no false sightings in two absent scenes. It accepts any word, while the prompt-free vocabulary lacks e.g. wallet and remote control. Speed ≈ 15–20 ms alone, ≈ 32 ms together with the closed-set model.
- **Not changed:** threshold 0.10 would catch a watch lying flat (73.4 % of frames) but false-positive evidence is only two scenes; revisit with more absent/cluttered scenes. Keys are not found by any tested model.

#### History (before Part B)
- **Decided so far (2026-10-23):** keep the closed-set `best.pt` for its 15 classes (fastest: 8–9 ms; D-05). Targets it cannot detect go to an open-vocabulary model run through the installed Ultralytics package, behind the same `detect(frame)` interface (`module2_vision/detection/open_vocab_detector.py`).
- **Candidates and Part A evidence** (`experiments/2026-10-23_open_vocab_comparison/`): all run at ≥ 30 FPS model-only on the RTX 3050. Prompt-free YOLOE needs no text encoder but only knows its 4,584 names (watch, key, slipper yes; wallet, remote control no). Text-prompt YOLOE and YOLO-World accept any word but need a text encoder (254 MB / 354 MB) and the `clip` package.
- **Still to decide:** which model, from desk accuracy on watch / keys / slippers (EXP-06 Part B). Speed alone does not decide it.
- **Why not Grounding DINO / OWLv2:** heavier `transformers` dependency and a few FPS on 6 GB (roadmap R3 alternatives); not tested.

### D-14 · Prompt map for the open-vocabulary model
- **Decision (2026-10-23, approved by the user):** when the user asks for "keys" or "key", the open-vocabulary model gets the prompt `bunch of keys`; speech still uses the user's word ("Keys, left."). Other targets keep their own word as the prompt ("watch" is already the best watch prompt). Implemented as `OPEN_VOCAB_PROMPTS` in `module2_vision/config/config.py` (env format `target=prompt1|prompt2;…`), applied in `detection/detector_factory.py`; mapped words the model can't search for fall back to the target word.
- **Evidence:** `experiments/2026-10-23_prompt_wording/` (EXP-07): keys on a table 99.7 % found with `bunch of keys` vs 0 % with `key`, `keys`, `keychain`, `car key`; 0 % false sightings in a "no keys" scene.
- **Open risks:** one recording per scene; keys held in the hand still 0 %; false positives with a person in view untested for this prompt.

### D-15 · On-device speech recognition
- **Decision (2026-10-23):** the app recognises speech on the laptop with faster-whisper (`task="translate"`: any language → English text, so the parser of D-02 is unchanged). This is `ASR_BACKEND=whisper`, the default, in `module1_audio/speech/whisper_stt.py`, chosen through `speech/transcriber_factory.py`. Settings live in `speech/asr_config.py`:
  - `ASR_MODEL_SIZE` (default `large-v3`, provisional);
  - `ASR_LANGUAGE` (the user's language; default `auto`);
  - device and compute type (auto: GPU `int8_float16`, CPU `int8`).
- Sarvam (`ASR_BACKEND=sarvam`) needs `OFFLINE_MODE=false` and stays the cloud reference for EXP-08.
- **Why:** offline operation is the project's USP (D-16). Whisper is the only offline candidate that translates to English in one step, it is MIT-licensed, and it was already a dependency (EXP-02).
- **Rejected:**
  - `large-v3-turbo`: not trained for translation.
  - SeamlessM4T / MMS: CC-BY-NC, which blocks the final product.
- **Still open:** the model size and whether Indic languages are routed to AI4Bharat IndicConformer + IndicTrans2 (MIT). EXP-08 decides, by object accuracy per language with ≤ 2 s latency (`experiments/2026-10-23_multilingual_offline_asr/`).
- **Evidence so far:** English smoke test only, 10/10 objects with tiny/base on the GPU at ~0.1 s (EXP-08 smoke). No multilingual evidence yet.
- **Update 2026-10-27 (EXP-08 run 1, 120 Hindi + English clips, 3 speakers):** large-v3 90 % object accuracy in Hindi and 90.0–91.7 % in English; tiny/base only 33 %/55 % in Hindi. With the language given, large-v3 has a median of 0.55 s and a maximum of 1.73 s, which is within the 2 s rule. Provisional choice: large-v3 (already the `ASR_MODEL_SIZE` default) with `ASR_LANGUAGE` set by the user. Still open: `small`/`medium`, the Sarvam reference, and noisy conditions.
- **Decided 2026-10-27 (same day, all sizes + Sarvam):** by the EXP-08 rule, **large-v3 with the language given** for Hindi and English. English: 90.0 % within 2 s (auto 91.7 % has a 2.22 s clip). Hindi: tied with medium at 90.0 %. Fallback for smaller devices: medium+hint (1.5 GB; 90.0 % HI, 86.7 % EN, 0.35 s). The cost of going offline: 5–6 points below Sarvam (95.8 %). The AI4Bharat route is not pursued for now (medium and large-v3 both reach 90 % in Hindi; it would need an install). No noisy re-check (D-19).

### D-16 · Offline by default; laptop prototype for the paper
- **Framing superseded by D-22 (2026-11-07):** offline operation stays the default (a microcontroller has no network anyway), but it is no longer the selling point; the contribution is the own distance model and its chip fit.
- **Decision (2026-10-23, user direction):**
  - Every session runs without internet. `OFFLINE_MODE` (default on) sets `YOLO_OFFLINE`, `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` before model libraries load, which stops Ultralytics' online check, telemetry and auto-update.
  - Missing model files fail fast (`module2_vision/tools/offline_check.py` is the pre-flight).
  - The paper uses the laptop prototype. The phone/glasses product is future work, supported by CPU-only measurements (EXP-10) rather than a rewrite.
- **Why:** cloud assistants (e.g. Gemini) need a connection. Offline also means privacy (no audio or video leaves the device), no network latency, and working without connectivity.
- **Caveat for the paper:** on-device object detection alone is not new. Google Lookout describes on-device vision, and several apps advertise offline detection. The claim must be the combination: offline multilingual spoken request + open-vocabulary target + continuous guidance to arrival, measured against a cloud baseline. Check related work before writing "first".
- **Not yet verified:** a full session with the network physically off (EXP-09).

### D-17 · Replies in the user's language
- **Decision (2026-10-23):**
  - Every spoken sentence lives in one table, `module2_vision/guidance/phrases.py`, with per-language object names. English is unchanged; Hindi is a draft.
  - Replies use the recogniser's language when that language has a table **and** an installed voice (Windows SAPI, `audio_feedback/tts_speaker.py` `voice_languages()`); otherwise they fall back to English. `REPLY_LANGUAGE` (`auto` or a code) overrides this.
  - No machine translation at runtime.
- **Why:** the guidance vocabulary is small and fixed (~15 templates), so reviewed tables are more reliable than MT and cost nothing at runtime.
- **Open:**
  - The Hindi table must be checked by a native speaker. It is worded so no verb agrees with the object's gender.
  - **Update 2026-10-27:** reviewed by a native Hindi speaker (the user); accepted unchanged. The Windows Hindi voices (Hemant, Kalpana) were installed the same day. They are OneCore-only voices, so the assistant also reads the OneCore voice list (`tts_speaker.py`); Hindi replies now use Hemant.
  - This machine has English voices only, so Hindi replies need a Windows Hindi voice (install approval).
  - Other languages need their own table and voice; until then they get English replies (a stated limitation).

### D-18 · Paper scope: Hindi and English; Sarvam within free credit
- **Decision (2026-10-25, user direction):**
  - The paper is the priority; the full product can follow later. Only work the paper's claims need is done now.
  - EXP-08 records and evaluates **Hindi and English only** (code-mixed Hinglish counts as Hindi, as spoken naturally). The user and the available speakers don't speak other languages. This replaces the EXP-08 target of "≥ 4 languages".
  - The Sarvam cloud baseline runs only while the account's free credit covers it; the project has no budget for paid calls.
- **Consequence for the paper:** the system supports any language Whisper/Sarvam accept, but only Hindi and English are measured. Other Indian languages are a stated limitation and future work; don't claim accuracy for them.

### D-19 · EXP-08: quiet room only
- **Decision (2026-10-27, user direction):** the noisy-condition recordings planned in the EXP-08 protocol are dropped. Run 1 (120 quiet clips, 3 speakers) is the final EXP-08 data set; D-15 stands on it.
- **Why:** the paper is the priority (D-18), and the quiet run already answers the model choice.
- **Consequence for the paper:** recognition accuracy is reported for a quiet room only. Robustness to background noise (TV, traffic, other speakers) is a stated limitation; don't claim it.

### D-20 · Arrival area per target; arrival announced only when confirmed
- **Decision (2026-10-27):** amends D-07. `ARRIVAL_AREA_BY_TARGET` (config, env-overridable) sets the "reached" box area per target: watch 0.03, keys/key 0.09; every other target keeps 0.22. `SpatialLocator.for_target()` applies it in `assistant.py`, `main.py` and the controller's default. The arrival message is spoken only when the 5-frame confirmation completes.
- **Why:** in EXP-09 run 1 no watch/keys session could end. The worn watch's box peaked at 4.1 % and the keys' at 11.2 % before the open-vocabulary model lost them, and the arrival message had been spoken on a single unconfirmed frame (`experiments/2026-10-27_offline_end_to_end/`).
- **Limits:** the values come from one 25 s probe per object, one tester, the laptop webcam. Other small open-vocabulary objects (glasses, wallet, medicine, charger) keep 22 % and may show the same problem; they haven't been probed. As with D-07, area is not distance.

### D-21 · Requests detected as Urdu get Hindi replies
- **Decision (2026-10-27, user direction):** amends D-17. With `REPLY_LANGUAGE=auto`, a recogniser language of `ur` selects the Hindi phrase table and voice (`REPLY_ALIASES` in `module2_vision/guidance/phrases.py`). A forced `REPLY_LANGUAGE` still wins, and without a Hindi voice the reply stays English. The logged `spoken_language` keeps the recogniser's code (`ur`).
- **Why:** with language detection on (`ASR_LANGUAGE=auto`, the default), Whisper large-v3 labelled 21 of 60 Hindi clips as Urdu in EXP-08, although all 21 gave the right object (C23). There is no Urdu table, so those users got English replies; this happened in 3 of 4 of the user's informal sessions on 2026-10-27. Spoken Hindi and Urdu are largely mutually intelligible, and the project's Hindi table is the closer match.
- **Alternatives rejected:** a fixed default language (`ASR_LANGUAGE=hi`) would make English speakers change a setting; no change would leave the problem as a limitation.
- **Limits:** an Urdu speaker gets Hindi (Devanagari-based TTS) replies, not Urdu; untested with Urdu speakers. Not yet re-run on hardware; a desk check in auto mode is pending.

### D-22 · Phase 2 (TinyReach): tiny detector + own distance model under a microcontroller budget
- **Decision (2026-11-07, user direction after the mentor's second review):**
  - Build and evaluate our own parts: a scaled-down YOLO26 detector ("pico-A", 49 indoor COCO classes, trained from scratch) and a distance model (pinhole prior + small learned correction) that drives guidance and arrival.
  - Every part we build must fit a microcontroller-class budget, measured by a chip-fit report (int8 size, working memory, single-thread CPU latency). The laptop build comes first; a real board only after the mentor approves.
  - Speech recognition and the parser are unchanged (Whisper on the laptop; not the research focus). Cloud services are rejected.
  - New code lives in `module3_edge/` (packages prefixed `edge_`); `module1_audio` and `module2_vision` stay as the laptop profile, teacher and baselines.
- **Why:** the mentor's review rejected the offline laptop version as not novel (all models pre-built) and not deployable on a microcontroller, and asked for a model of our own, e.g. for distance. EXP-11 showed the 15-class fine-tune gave no gain over stock YOLOv8n (C24), and D-20 showed that box area is not distance.
- **Plan and reasoning:** `paper_notes/WORK.md` (milestones M0–M10), `paper_notes/EXPLANATION.md`.
- **Supersedes:** the "offline as USP" framing of D-16.
- **Amended by D-28 (2026-11-09):** an optional online mode may use a stronger remote model; the on-device path stays the default and the research contribution.

### D-23 · Phase-1 cleanup scope (M0)
- **Decision (2026-11-07, user approved the list):** phase 1 was committed on `main` and tagged `v1-offline-laptop`; work continues on `feature/tinyreach` (with `paper/prep` merged). Removed from the working tree (all kept at the tag and in the user's backup zip):
  - **A** caches (`__pycache__/`, `.pytest_cache/`).
  - **B** result files duplicated byte-for-byte (SHA-256) in `experiments/`: `module1_audio/evaluation/runs/*`, `module2_vision/tools/results/` trial CSVs, `module2_vision/training/eval/baseline_val2017_*`. The one non-identical file (`openvocab_benchmark_2026-10-23.csv`, 4 extra CPU rows) was moved to EXP-06 as `openvocab_benchmark_2026-10-23_with_cpu_rows.csv`.
  - **C** the three informal session logs were moved to `experiments/2026-10-28_informal_demo_sessions/`.
  - **D** the Stage-1 cloud ASR benchmark (`evaluate_models.py`, `graph.py`, `plot_results.py`, `semantic_eval.py`, `metrics.py`, `whisper_adapter.py`, gold/reference/result CSVs, chart, 10 sample WAVs, and their tests). `record_samples.py` kept (imported by `record_multilingual.py`).
  - **E** the Sarvam cloud backend (`sarvam_stt.py`, its tests, the `sarvam` option in the factory, config, bridge, offline check and benchmark, `SARVAM_API_KEY`, `.env` loading). `.env` itself kept on disk (user's choice).
  - **F** rejected open-vocabulary models and trial tools: `yolov8s-worldv2.pt`, `clip/`, `yoloe-26s/26n-seg-pf.pt`, `last.pt`; `tools/openvocab_benchmark.py`, `openvocab_trials.py`, `detection_trials.py` and tests; the `world` / `yoloe-pf` kinds of `OpenVocabDetector`.
  - **G** RefCOCO (`data/raw/refcoco`, `refcoco_processed.csv`), `module2_vision/notebooks/`, `data/raw/coco2017/_zips/`.
  - **H** phase-1-only research files: EXP-01, EXP-02, EXP-04 folders, `PROJECT_AUDIT.md`, `dataset/eda/`, `dataset/figures/`, `MODULE_2_WORK_SUMMARY.md`, `STAGE_1_RESEARCH_FINDINGS.md`, fig_01–13, tables 01–08 and their scripts, and the paper notes `PAPER_RESULTS_DISCUSSION.md`, `FACULTY_DEMO_SUMMARY.md`, `MENTOR_SUMMARY_2026-10-27.md`, `VIVA_PREP_2026-10-28.md`, `IMPLEMENTATION_ROADMAP.md`.
  - **I** `_to_delete/` (already gone). **J** local branches `feature/offline-multilingual`, `fix/integration-repairs`, `paper/prep` (all merged; remote branches untouched).
  - `requirements.txt`: `sarvamai`, `python-dotenv`, `jiwer`, `ipykernel` removed (no users left). `pandas`/`scikit-learn` kept (`training/train.py`).
- **Why:** one source of truth for phase 2; phase-1 evidence stays reachable at the tag. Older LOG, decision and experiment entries keep their original paths as history.
- **Effect on results:** none. Frozen experiment files were not changed. Test counts after the cleanup: module1 126 → 74, module2 226 → 210 (removed tests belonged to deleted code).

### D-24 · pico-A class set: 49 indoor COCO classes
- **Decision (2026-11-07, WORK.md M1):** pico-A and the edge profile use `EDGE_CLASSES` (`module3_edge/edge_training/classes.py`, the only place the list is written): all 80 COCO classes minus vehicles (bicycle, car, motorcycle, airplane, bus, train, truck, boat), street objects (traffic light, fire hydrant, stop sign, parking meter, bench), farm/wild animals (bird, horse, sheep, cow, elephant, bear, zebra, giraffe) and outdoor sports (frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket). 49 classes, COCO order; a unit test checks the names against the COCO category list.
- **Why:** an indoor assistant doesn't need the removed classes, and the class count costs little in a model this small. Measured pico-A size by class count (`module3_edge/edge_training/pico_a_size_by_classes_2026-11-07.json`, Ultralytics `get_num_params` / `get_flops` at 224): 15 classes 387,266 params / 0.178 GFLOPs; **49 classes 414,228 / 0.196**; 80 classes 475,112 / 0.236.
- **Data:** train = COCO train2014 images with ≥ 1 kept box (67,705 images, 439,507 boxes); val = all 5,000 COCO val2017 images (932 background, 26,779 boxes, as EXP-11 kept background images). No image id overlap. Build report: `module3_edge/edge_training/build_report_2026-11-07_100402.json`.
- **Kept for comparison:** the 15-class `data/yolo_dataset` (phase 1, EXP-03) and `data/yolo_val2017_15cls` (EXP-11).

### D-25 · Distance data: NYU Depth V2 + a short own-camera check
- **Decision (2026-11-07, user direction; WORK.md M2):** the distance model is trained and tested on NYU Depth V2 (labelled set, 1,449 images, depth-camera distances, official 795/654 split, validation = 15 % of the training images grouped by scene), plus a 30-minute own-camera check (M3: 4 objects × 5 distances) instead of recording 12 objects in two rooms.
- **Why:** less manual work; public data make the result reproducible; typical object sizes come from NYU (`class_sizes_nyu_v1.csv`) instead of hand measuring.
- **Class mapping:** NYU names → `EDGE_CLASSES`: 32 exact matches automatic; 41 near matches approved by the user on 2026-11-07, 13 rejected (lists in `experiments/2026-11-07_nyu_edge_dataset/README.md`).
- **Known limit (found in M2):** NYU's raw depth has no readings closer than about 0.71 m (smallest kept instance 0.72 m), so within reach (≤ 0.45 m) cannot be learned or tested on NYU. The own-camera check is the only place it can be measured.
- **Evidence:** `experiments/2026-11-07_nyu_edge_dataset/` (report, per-class counts, histogram).

### D-26 · NYU-Edge: drop clipped and far instances
- **Decision (2026-11-08, user):** before NYU-Edge v1 is frozen (M4), drop (a) the 82 instances whose distance is exactly 10.0 m, the file's `maxDepth`, i.e. a clipped sensor maximum, not a real distance; (b) every instance farther than 5.0 m. Training and evaluation use only distances ≤ 5.0 m. Dropped instances stay listed with their reason (`excluded_instances` file), not deleted.
- **Why:** the 10.0 m values are not measurements; beyond 5 m the Kinect depth is less reliable, and the assistant's use is 0.3–3 m.
- **Threshold:** `NYU_MAX_DISTANCE_M = 5.0` (env-overridable), added in M4.
- **Evidence:** M2 report `experiments/2026-11-07_nyu_edge_dataset/` (82 instances at 10.0 m: clothes 17, wall 16, column 12, door 7, ceiling 5).

### Related user decisions, 2026-11-08 (recorded in WORK.md, not separate D-entries)
- Own-camera check distances extended with 0.30 and 0.40 m (M3), so within reach is tested at all.
- M5 adds a close-range guard: below about 0.75 m (smallest NYU training distance) the distance comes from the physics prior alone or blends towards it; results reported with and without the guard.

### D-27 · Chip budget: fit both boards
- **Decision (2026-11-09, user):** the boards available are an ESP32-S3 (512 KB internal SRAM + up to 8 MB external PSRAM) and a Grove Vision AI V2 (2.5 MB internal SRAM, no PSRAM) (user's figures; datasheets fetched and cited in M7). Every on-device model must fit **both**.
- **Fit rule used:** peak activation memory (int8) ≤ 512 KiB, so activations stay in the ESP32-S3's internal SRAM, **and** int8 weights + peak activations ≤ 2.5 MiB (Grove V2 holds everything in SRAM).
- **Evidence:** `experiments/2026-11-07_pico_a_training/run3_design_2026-11-09/` (candidate sizes, working-memory estimates). The peak is at the first layer, so it depends on input size and first-layer channels only. Configurations that fit: current pico-A, "deep ×2" (`max_channels` 1024) and "deep ×2, 2 blocks" at 224 or 256 × 320; a plain 1.5× width does not fit at 256 × 320; stock YOLO26n does not fit the Grove V2 (weights + activations 2.85 MB at 224).
- **Consequence:** the camera frame is QVGA (320 × 240) padded to **256 × 320**, because 240 is not a multiple of the model stride 32. The run-3 configuration (B or E, trained at 320) is the user's choice (pending).

### D-28 · Optional online mode
- **Decision (2026-11-09, user):** the assistant may offer an online mode. When a connection is available, a request goes straight to the strongest available model; without a connection it uses our on-device models (pico-A + distance model), as before.
- **Why (user):** the stronger models can be used when available; the on-device path covers the offline case and the small objects pico-A misses.
- **Amends:** D-22's "cloud services are rejected" for this optional mode only. The on-device path stays the default and the research contribution.
- **Status (2026-12-07):** **Out of scope / unimplemented in Phase 2 (`edge_runtime`).** The cloud fallback was never implemented in `edge_runtime`; all Phase 2 evaluations, exports, and paper claims remain strictly offline.

### D-29 · Arrival by estimated distance (`"prior"` guard default aligned 2026-12-07)
- **Proposal (2026-11-10, from EXP-14):** "within reach" = estimated distance ≤ `REACH_DISTANCE_M` (0.45 m) for `ARRIVAL_CONFIRM_FRAMES` frames in a row, using the `"prior"` close-range guard (pinhole prior alone below 0.75 m).
- **Resolved in code (2026-12-07):** `CLOSE_RANGE_GUARD_MODE` in `edge_config/config.py` and `distance_estimator.py` aligned to `"prior"` (fixing `"blend"` drift). Baseline CLI flags retain safe stock defaults (`EDGE_DETECTOR="yolo26n"`, `--distance-model="m5"`) when trained `runs/` weights are absent on fresh checkouts, while `edge_pilot/run_exp17.py` explicitly launches `--detector r4a --distance-model feature --arrival distance`. End-to-end live verification stays logged in `EXP-17`.

### D-30 · Default detector for the edge profile (resolved 2026-12-07)
- **EXP-15 (2026-11-12) context:** `pico_r3` at 320 px (`0.280` NYU ≤ 2 m) trailed stock `yolo26n` 320 (`0.424`) and missed all `book` / `remote` OwnCheck placements. D-31 pivoted to Grove Vision AI V2 only (`≤ 200 ms`, `≤ 2,432 KiB` SRAM).
- **Resolution (2026-12-07, EXP-19 finished 200-ep `Run 4a` + EXP-20 + EXP-17):** Fine-tuning pretrained YOLO26n on the 49 edge classes (`r4a_320`, 2,384,391 params, 200/200 ep, ep 197 `best.pt`) achieves `0.2579` PyTorch / `0.2410` int8 mAP50-95 and `0.426` PyTorch / `0.408` int8 NYU ≤ 2 m detection rate (surpassing stock `yolo26n` int8's `0.398`), compiles 100 % to the Ethos-U55 NPU in **112.9 ms** (**112.8 ms** when outputting stride-8/16 neck maps `--with-features`, `1,121.8 KiB` SRAM, `0 CPU ops`), and enables the `192-d` `EXP-20` feature head (`0.356–0.379 m` MAE on matched NYU detections, `0.422–0.477 m` across all 3 seeds on `OwnCheck v1`, `0.061 ms` NPU overhead). Verified end-to-end in `EXP-17` (`12/12` arrivals, `12/12 guidance OK` at `target_conf = 0.15`). `r4a` + `EXP-20` feature head is therefore confirmed as the default edge accuracy configuration, while `pico_r3` (`53.5 ms`, `18.7 FPS`, `641 KiB` SRAM, `0.376–0.403 m` on matched boxes) is retained as the low-latency/low-SRAM Pareto point. *(User has no physical Grove V2 hardware now, so board timings stay Vela estimates.)*

### D-31 · Target the better board only (supersedes D-27)
- **Decision (2026-11-12, user):** keep a microcontroller budget and keep improving pico-A (not a switch to a stock detector), but fit **one** board, the better one, and let the model grow to what fits it. No own-camera photo collection for training (option C in the 2026-11-12 LOG entry declined).
- **Board: Grove Vision AI V2** (user confirmed 2026-11-12, after checking it can be worn, e.g. on glasses):
  - Himax WiseEye2 HX6538: Cortex-M55 400 MHz + 150 MHz, **Ethos-U55 NPU** up to 400 MHz, about 2.4 MB on-chip SRAM, 16 MB external flash (Seeed spec list via CNX Software, 2024-01-19).
  - The ESP32-S3 has no NPU (vector instructions on two 240 MHz LX7 cores); Espressif's YOLO11n at 320 takes 6,184 ms per frame (run-3 design §3).
  - Vela's `Shared_Sram` mode (the U55 mode) reads weights from flash and keeps only the tensor arena in SRAM (Arm Vela docs). So D-27's "weights + activations ≤ 2.5 MiB" was stricter than the Grove needs.
- **New fit rule (finalised in M7 from Vela's reports):** Vela-compiled int8 model, `Shared_Sram`: arena ≤ the SRAM left after firmware and camera buffers (to be measured), weights in flash, and **≤ 200 ms per frame (≥ 5 FPS), user decision 2026-11-12**. Operators must map to the NPU (TopK/Gather in firmware, D-27 note).
- **Consequence:** stock YOLO26n (peak activations ≈ 0.7–0.9 MB at 256 × 320 / 320) is no longer excluded on memory; the size limit becomes NPU latency. pico-A's next run can start from pretrained YOLO26 weights at a larger scale.


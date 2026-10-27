# References

- `references.bib`: BibTeX for the datasets, models and tools the project actually uses. Written from memory on 2026-10-21; **all entries checked on 2026-10-27** against the publisher, proceedings or project page (each `note` names the source). Strip the notes when copying into the paper.
  - Corrections made on 2026-10-27:
    - COCO: LNCS vol. 8693, pp. 740–755, DOI added.
    - ReferItGame: pp. 787–798, DOI added.
    - Yu 2016 and Mao 2016: pages and DOIs added.
    - Whisper: PMLR 202, pp. 28492–28518.
    - Ultralytics: key `jocher2023yolov8` → `jocher2023ultralytics`; title "Ultralytics YOLO"; author order Jocher, Qiu, Chaurasia (per `CITATION.cff`).
    - spaCy: the DOI is a concept DOI, so state the version (3.8) in the text.
    - Sarvam: now cites the Saaras docs page with an access date.
  - Added on 2026-10-27 (models the system or experiments use): `jocher2026yolo26` (YOLOE-26; arXiv preprint, Ultralytics' preferred citation), `wang2025yoloe` (ICCV 2025), `cheng2024yoloworld` (CVPR 2024), `systran_fasterwhisper` (software; no preferred citation).
  - Related work added on 2026-10-27: 14 entries (assistive apps, object finding for blind users, Indian-language speech recognition), with notes below. Entries with a `VERIFY` field (7) still need that field checked.
- Papers read: the notes below come from **abstracts, title pages and project pages only** (2026-10-27). Read the full paper before citing a specific result from it.

## Reading notes

<!-- Template:
### <bibkey> — <short title>
- Read: YYYY-MM-DD
- Claim / method:
- Relevance to us:
- Differences / limitations:
-->

### Commercial assistive apps

### google_lookout — Google Lookout
- Read: 2026-10-27 (Google help page, Google blog)
- What: Android app (2018) that speaks objects, text and people; on-device models (TensorFlow Lite). Find mode (beta, 2024) finds 7 fixed categories (seating and tables, doors and windows, cups, bottles and cans, utensils, vehicles, bathrooms) and says direction and distance.
- Relevance: the nearest product to our search mode, and proof that on-device detection is not new (so no "first offline" claim).
- Differences: fixed categories; nothing found on whether Find mode works offline or which languages it speaks. No paper.

### microsoft_seeingai_findmythings, morrison2023findmythings, wen2024findmythings — Find My Things (Seeing AI)
- Read: 2026-10-27 (title pages and abstracts of both papers, Microsoft story)
- What: a teachable recognizer. The user records four videos of a personal object; a personal model is built on the phone within seconds; the app then guides the user to it with audio, haptic and visual cues. Designed with blind co-designers (ASSETS 2023); shipped in Seeing AI in 2024.
- Relevance: the closest published system: on-device, personal objects (keys, earbuds), guidance to the object. Its user-centred evaluation is what our paper lacks (R7).
- Differences: each object must be taught first; we name any object by voice with no teaching (open vocabulary), in Hindi or English, fully offline including speech recognition. They are a phone app with users; we are a laptop prototype with one tester.

### bemyeyes_bemyai — Be My AI
- Read: 2026-10-27 (Be My Eyes blog, press release)
- What: GPT-4-based scene description with follow-up questions (2023), alongside human volunteers.
- Relevance: the cloud end of the design space; describes rather than guides.
- Differences: needs a network connection and sends images to a cloud model.

### Research on finding objects and visual questions

### bigham2010vizwiz, gurari2018vizwiz — VizWiz
- Read: 2026-10-27 (abstracts)
- What: blind users photograph and ask spoken questions, answered by crowd workers (2010); the resulting dataset of 31,000+ visual questions became a vision benchmark (2018). Photos by blind users are often blurred or badly framed.
- Relevance: motivation (finding things is a common need) and the image-quality caveat for any camera aimed by a blind user.
- Differences: question answering, not real-time guidance.

### kacorri2017teachable, massiceti2021orbit — teachable recognizers and ORBIT
- Read: 2026-10-27 (abstracts)
- What: blind users train personal recognizers from a few photos (CHI 2017; accuracy over 90 % for some participants); ORBIT collects 3,822 videos of 486 objects filmed by 77 blind and low-vision people to benchmark this (ICCV 2021).
- Relevance: generic detectors trained on sighted people's photos transfer poorly to blind users' framing; our COCO-trained detector shares that risk (limitation).
- Differences: recognition of personal objects vs our detection of named object types plus guidance.

### sridhar2025navisense — NaviSense
- Read: 2026-10-27 (arXiv abstract)
- What: phone app that combines conversational AI, vision-language models, AR and LiDAR; the user names an object in natural language and gets audio-haptic guidance. 12 blind and low-vision participants; faster retrieval than existing tools.
- Relevance: closest to our "name it → guided to it" interaction, with a user study.
- Differences: needs LiDAR; whether it runs on-device and which languages it supports is not stated in the abstract. Preprint.

### marquezcarpintero2026aiden — AIDEN
- Read: 2026-10-27 (arXiv abstract)
- What: YOLO detection plus LLaVA scene description and OCR; a "Find an Object" mode with haptic guidance to centre the object. Pilot study. IEEE Access 2026.
- Relevance: same YOLO-based find-and-centre idea.
- Differences: closed-set YOLO with an LLM for description; processing location and languages not stated in the abstract.

### liu2026robofind — RoboFind
- Read: 2026-10-27 (arXiv abstract)
- What: a quadruped robot searches for a personal object taught on a smartphone; 85 % mission success vs 25 % for a baseline.
- Relevance: shows the field moving to agents and robots; mention only as contrast.
- Differences: robot does the search; ours guides the person.

### Speech recognition for Indian languages

### bhogale2023vistaar — Vistaar / IndicWhisper
- Read: 2026-10-27 (abstract, ISCA page)
- What: 59 benchmarks across 12 Indian languages; Whisper fine-tuned on 10.7k hours (IndicWhisper) has the lowest WER on 39 of them. Results vary strongly between benchmarks.
- Relevance: the natural upgrade path for our Hindi recognition and a citation for "off-the-shelf Whisper is weaker on Indian languages" (our tiny/base Hindi results, C20).
- Differences: transcription WER on general speech; we measure whether a short find-request yields the right object, with translation to English.

### javed2024indicvoices — IndicVoices
- Read: 2026-10-27 (abstract, ACL Anthology)
- What: 7,348 hours from 16,237 speakers in 22 languages, 1,639 hours transcribed; IndicASR model for all 22 scheduled languages.
- Relevance: the data source for extending beyond Hindi (limitation 10) and for a noisy, many-speaker test set (limitation 11).
- Differences: corpus and ASR model; no assistive application.


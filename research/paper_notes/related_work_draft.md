# Section 2 — Related work (draft, 2026-10-27)

Draft prose for paper section 2 (`outline.md`). Citation keys are from `../references/references.bib`. The descriptions of other work come from abstracts and project pages only (`../references/README.md`); read the full paper before stating any number from it. Keys with a `VERIFY` field must be fixed before submission.

## 2.1 Assistive apps for finding things

Commercial apps already put computer vision in the hands of blind and low-vision users. Google Lookout announces objects, text and people with on-device models, and its Find mode guides the user towards one of seven fixed categories, such as seating, doors or bottles \cite{google_lookout}. Microsoft's Seeing AI includes Find My Things, a teachable recognizer: the user records four short videos of a personal item, a personal model is built on the phone, and the app then guides the user to the item with audio, haptic and visual cues \cite{morrison2023findmythings, wen2024findmythings}. Be My AI answers questions about a photo with a cloud vision-language model \cite{bemyeyes_bemyai}, continuing the remote-assistance model of VizWiz, where crowd workers answered blind users' spoken visual questions \cite{bigham2010vizwiz}.

These systems show that on-device detection and guidance to an object are established ideas; we do not claim either as new. What they leave open is the combination we study: a target named freely by voice in an Indian language, recognised without a network connection, and found without first teaching the system the object.

## 2.2 Research on object finding for blind users

Photos taken by blind users differ from the web photos most detectors learn from: they are often blurred, badly framed or partly covered \cite{gurari2018vizwiz, massiceti2021orbit}. Teachable recognizers address this by letting users train on their own objects \cite{kacorri2017teachable, massiceti2021orbit}, at the cost of a teaching step for every object. Recent prototypes move to natural-language requests: NaviSense combines conversational AI, vision-language models and LiDAR to guide users to a named object, and reports faster retrieval than existing tools with 12 blind and low-vision participants \cite{sridhar2025navisense}; AIDEN pairs YOLO detection with a vision-language model and a haptic mode that centres the object \cite{marquezcarpintero2026aiden}; RoboFind hands the search to a legged robot \cite{liu2026robofind}.

Our system sits between the fixed-category and teachable approaches. A closed-set detector covers 15 common indoor classes, and an open-vocabulary detector \cite{wang2025yoloe, jocher2026yolo26} takes any other word as a text prompt, so a new object needs no teaching. Unlike NaviSense and AIDEN, every model, including speech recognition, runs on the laptop. Unlike all of the above, our evaluation is a single-tester desk study, not a user study (Section 7).

## 2.3 Open-vocabulary detection

Closed-set detectors such as YOLO \cite{jocher2023ultralytics} trained on COCO \cite{lin2014coco} only find the classes they were trained on. Open-vocabulary detectors accept class names at run time: YOLO-World adds vision-language pre-training to YOLO for real-time open-vocabulary detection \cite{cheng2024yoloworld}, and YOLOE supports text prompts, visual prompts and a prompt-free mode in one efficient model \cite{wang2025yoloe}; YOLOE-26 is its YOLO26-based version \cite{jocher2026yolo26}. We compare these on the same recorded frames (EXP-06) and find that prompt wording changes the result sharply, for example "bunch of keys" versus "keys" (EXP-07).

## 2.4 Speech recognition for Indian languages

Whisper \cite{radford2023whisper} recognises and translates many languages, but off-the-shelf models are weaker on Indian languages than on English. Vistaar benchmarks Indian-language ASR on 59 test sets and shows that Whisper fine-tuned on Indian speech (IndicWhisper) has the lowest error on most of them \cite{bhogale2023vistaar}; IndicVoices provides 7,348 hours from 16,237 speakers in 22 languages \cite{javed2024indicvoices}. Cloud services such as Sarvam's Saaras \cite{sarvam_saaras_v3} translate Indian-language speech to English directly. We use on-device faster-whisper \cite{systran_fasterwhisper} in translate mode and measure, rather than word error rate, whether a short find-request in Hindi or English yields the right object, against Sarvam as a cloud reference (EXP-08).

## Positioning (for a comparison table, if the venue allows one)

| System | Target named by | Objects | Teaching step | Speech / languages | Runs without network | Evaluation |
|---|---|---|---|---|---|---|
| Lookout Find mode \cite{google_lookout} | menu | 7 categories | no | app UI | detection on device; Find mode offline not stated | product |
| Find My Things \cite{morrison2023findmythings} | own taught objects | personal items | yes (4 videos) | app UI | on-device model | design + user evaluation |
| Be My AI \cite{bemyeyes_bemyai} | free question | any (description) | no | — | no (cloud) | product |
| NaviSense \cite{sridhar2025navisense} | natural language | any | no | not stated in abstract | not stated in abstract | 12 BLV participants |
| AIDEN \cite{marquezcarpintero2026aiden} | mode selection | YOLO classes | no | not stated in abstract | not stated in abstract | pilot study |
| **Ours** | voice, Hindi or English | 15 classes + open vocabulary | no | on-device Whisper; replies in Hindi or English | **yes, all stages (C19)** | one tester, one desk (EXP-09) |

"Not stated in abstract" cells must be checked in the full papers before the table is used.

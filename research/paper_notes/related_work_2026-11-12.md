# Related work scan and novelty check (2026-11-12)

**What this is:** a first, non-exhaustive web search (9 queries, 2026-11-12) to check what is new about TinyReach before run 4. It is based on abstracts, publisher pages and search summaries, **not full texts**. Numbers quoted from papers must be checked in the full text before they go into the paper. Asked for by the user after the M6 result (D-31 context).

## 1. Distance of an object from its detection box (monocular)
| Work | What it does | Relation to us |
|---|---|---|
| **DisNet** (Haseeb et al., IROS-W PPNIV 2018) | Small fully connected net maps box width/height/diagonal (normalised) to distance; YOLOv3 boxes; LiDAR ground truth; railway and road scenes. | Closest to our separate distance MLP. Ours differs: per-class physical size prior (pinhole) with a learned **correction**, indoor near range, close-range guard. |
| Franke et al. (ICCV-W 2021) | Improves DisNet for long range by box augmentation with projective geometry. | Long-range outdoor; opposite end from us. |
| Zhu & Fang, "Learning Object-Specific Distance from a Monocular Image" (ICCV 2019) | Distance regressor on image features of the box, class as auxiliary task; KITTI. | Learned, heavy (CNN features); not size-prior based, not embedded. |
| **Dist-YOLO** (Vajgl et al., Applied Sciences 2022, doi 10.3390/app12031354) | Adds a distance output to every YOLOv3 prediction, shared backbone, extra loss term; same speed as YOLO; KITTI, reported MAE ≈ 2.5 m, ≈ 11 % relative. | **Prior art for a "distance head in the detector".** We cannot claim the idea of a distance head. |
| DECADE (arXiv 2410.19336, 2024) | Efficient distance-estimation modules for collision avoidance; uses Dist-YOLO as baseline. | Efficiency focus, driving domain. |
| EdgeYOLO+Depth (Fraunhofer) | Head-only instance depth output; ≈ 0.15 ms extra; 52 FPS on a phone (Galaxy S23). | Phone-class edge, not a microcontroller; INT8 not mentioned in what we saw. |
| ADG-YOLO (Drones 2025), ROD-YOLOv8 (IJIES 2025) | Similar-triangles ranging on detector boxes (pinhole, our B2 baseline) for UAV / road. | Our B2 baseline is this; our model corrects it. |
| Adaptive Object Detection for Indoor Navigation Assistance (Pratap et al., arXiv 2501.18444, 2025) | Empirical performance comparison of real-time YOLO/object detectors for indoor assistive navigation. | Contextualizes indoor assistive detector trade-offs alongside our EXP-15/EXP-19 benchmarks (previously misnoted here; checked primary PDF record 2026-12-07). |
| AVA-Bench (arXiv 2506.09082) | ≈ 9 K object-level absolute-depth pairs from NYU-Depth V2 and KITTI for foundation models. | Shows object-level NYU distance as a task; possible extra benchmark. |

## 2. Depth / distance on microcontrollers
- **µPyD-Net** (Peluso et al., CVPRW 2020; journal "Monocular Depth Perception on Microcontrollers for Edge Applications"): dense monocular depth, 8-bit, Cortex-M.
- Nadalini et al. (arXiv 2512.00086, 2025): µPyD-Net (107 K params) with on-device learning on a GAP9 MCU.
- TU Delft student study: depth on a Raspberry Pi Pico (Cortex-M0), INT8.
- **Not found:** per-object metric distance from detection boxes running on an MCU or an Ethos-U NPU.

## 3. Assistive object finding and reaching (BVI)
- Phone / depth-sensor systems: **NaviSense** (arXiv 2509.18672; VLM + AR + LiDAR, audio-haptic, 12 BLV participants), product localization wearable (arXiv 2601.12486; detection + VLM, spatial sonification), smart-glasses reaching with open-vocabulary detection (Displays 2026, abstract only), AISLA (depth camera + wristband).
- Hand/finger devices: FingerSight (vibrotactile ring), PalmSight (palm camera), tactile bracelet for grasping (Furtak et al., arXiv 2504.16502), IEEE 2018 study (verbal vs vibrotactile cues, objects located within ≈ 20 s on average), door-handle reaching with audio prompts (Niu et al., ICCV-W 2017), DLWV2 (NYCU; detector trained with box + distance, vibrotactile; users preferred distance-based cues).
- ESP32-class systems: ESP32-CAM + TF-Luna LiDAR for distance (J. Mobile Multimedia 2026); EyeWatch (ESP32-S3 camera, YOLOv8n + Depth Anything V2, depth evidently off-device); SightSense (ultrasonic); ESP32-CAM as a wireless camera with detection on a host.
- **Pattern:** distance comes from a depth sensor (LiDAR, stereo, depth camera), a phone, or off-board processing. Several authors prefer haptic cues for the final reach because audio masks environmental sound.

## 4. Where TinyReach is new (to be confirmed by a full-text review)
We found **no** work that does all of these together:
1. per-object **metric distance from a single RGB camera** using a **class-size physics prior plus a learned correction** with a **close-range guard** (EXP-14: NYU MAE 0.52 m vs pinhole 1.35 m; C25–C27);
2. **fully on a microcontroller NPU** (int8, Ethos-U55; EXP-16 probe: detector 100 % on the NPU), with no depth sensor, phone or host;
3. **indoor near range for reaching** (≤ 2 m bands, NYU-Edge v1, tape-measured OwnCheck), evaluated as detection rate per distance band, not only mAP (EXP-15);
4. for **blind and visually impaired users**, with spoken guidance and a blindfolded pilot (M9).

Supported framing: "an on-device reach-guidance model", not "a new detector" and not "the first distance head".

## 5. Claims we must not make
- That adding distance to a YOLO head is new (Dist-YOLO 2022, EdgeYOLO+Depth).
- That box-based distance regression is new (DisNet 2018).
- "First" anything: this search was not exhaustive. Write "to our knowledge, no prior work …" only after the full-text review below.
- That audio is the best final-reach cue: the literature leans to haptics; state audio as our choice and a limitation.

## 6. To read in full before writing the paper
Dist-YOLO; DisNet; Zhu & Fang 2019; EdgeYOLO+Depth; µPyD-Net (CVPRW 2020 + journal); NaviSense; DLWV2; the smart-glasses reaching paper (Displays 2026); Pratap et al. 2025 (arXiv 2501.18444, indoor detector benchmark); AVA-Bench (NYU object-depth subset); Furtak et al. 2025.

## Sources
- Dist-YOLO: https://www.mdpi.com/2076-3417/12/3/1354
- DECADE: https://arxiv.org/html/2410.19336v1
- DisNet: https://paperswithcode.com/paper/disnet-a-novel-method-for-distance-estimation ; https://project.inria.fr/ppniv18/files/2018/10/presentationHaseeb.pdf
- Franke et al. ICCVW 2021: https://openaccess.thecvf.com/content/ICCV2021W/ILDAV/papers/Franke_Bounding_Box_Dataset_Augmentation_for_Long-Range_Object_Distance_Estimation_ICCVW_2021_paper.pdf
- Zhu & Fang ICCV 2019: https://openaccess.thecvf.com/content_ICCV_2019/papers/Zhu_Learning_Object-Specific_Distance_From_a_Monocular_Image_ICCV_2019_paper.pdf
- EdgeYOLO+Depth: https://publica.fraunhofer.de/signposting/describedby/c9037a0d-ac9d-4147-b803-3c66795c2cb5
- ADG-YOLO: https://www.mdpi.com/2504-446X/9/10/707
- Indoor detection benchmark (Pratap et al.): https://arxiv.org/abs/2501.18444 (verified primary metadata; removed erroneous size-prior attribution on 2026-12-07)
- AVA-Bench: https://arxiv.org/pdf/2506.09082
- µPyD-Net: https://openaccess.thecvf.com/content_CVPRW_2020/html/w28/Peluso_Enabling_Monocular_Depth_Perception_at_the_Very_Edge_CVPRW_2020_paper.html
- Nadalini et al.: https://arxiv.org/abs/2512.00086v1
- NaviSense: https://arxiv.org/pdf/2509.18672
- Product localization: https://arxiv.org/pdf/2601.12486
- Smart glasses reaching: https://www.unboundmedicine.com/prime/citation/42266717/Assisting_the_blind_to_reach_daily_objects_using_smart_glasses.
- DLWV2: https://ir.lib.nycu.edu.tw/handle/11536/151050
- Niu et al. ICCVW 2017: https://openaccess.thecvf.com/content_ICCV_2017_workshops/papers/w22/Niu_A_Wearable_Assistive_ICCV_2017_paper.pdf
- Tactile bracelet: https://arxiv.org/pdf/2504.16502v1.pdf
- PalmSight: https://www.ri.cmu.edu/publications/palmsight-an-assistive-technology-helping-the-blind-to-locate-and-grasp-objects/
- IEEE 2018 reaching study: https://ieeexplore.ieee.org/document/8512918
- ESP32-CAM + LiDAR eyewear: https://journals.riverpublishers.com/index.php/JMM/article/view/30243
- EyeWatch: https://crml.eelabs.technion.ac.il/?p=5632

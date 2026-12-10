# Mentor summary — template (WORK.md M10 step 5)

Copy to `MENTOR_SUMMARY_<YYYY-MM-DD>.md` once M7b–M9 have results. One page. Every number must come from a result file; before sending, run
`.\.venv\Scripts\python research\results\scripts\check_numbers.py research\paper_notes\MENTOR_SUMMARY_<date>.md`
and resolve every line it prints (or state the source in the text).

## 1. Your feedback → our answer
- "Too heavy / needs a GPU, can't run on a microcontroller" → the pipeline compiled for the Grove Vision AI V2 (Ethos-U55 NPU), D-31. Numbers: `experiments/2026-11-12_chip_fit/chip_fit_*.md` (EXP-16) and the run-4 export.
- "Only combines pre-built models; build something of our own (e.g. distance)" → our distance model: physics prior + learned correction + close-range guard (EXP-14), and the feature-aware head on the detector's own features (EXP-20). Related work and what is new: `paper_notes/related_work_2026-11-12.md`.

## 2. Three key results (numbers + file paths only)
1. Distance: … (`experiments/2026-11-10_distance_model/distance_eval_*.json`, `experiments/2026-11-14_distance_head/distance_head_eval_*.json`)
2. Chip fit: … (`results/tables/table_14_chip_fit_exp16.md`)
3. End to end / pilot: … (`results/tables/table_15_sessions_exp17.md`, `table_16_pilot_exp18.md`)

## 3. Chip-fit table
Paste `results/tables/table_14_chip_fit_exp16.md`.

## 4. Not done / limits (from `claims_and_limitations.md` and WORK.md Appendix B)
No board run (latency = Vela estimate); distance trained on NYU's Kinect camera and scenes; own-camera check 4 objects; pilot with blindfolded sighted people; speech recognition still on the laptop.

## 5. Request
A Grove Vision AI V2 (Himax WiseEye2 HX6538) for the on-board measurement, plus the camera and a small speaker/earpiece board (EXP-16 shows the models fit; board specs cited there).

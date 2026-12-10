# Own-camera check: recording protocol (WORK.md M3, OwnCheck)

Written 2026-11-08. Camera setup sheet: `SETUP.md` (fill in on the day). Code: `module3_edge/edge_data/make_schedule.py`, `record_placements.py`.

## What is recorded
- 4 objects (user's choice, 2026-11-08): **bottle, cup, book, remote**. All are in `EDGE_CLASSES` and have a NYU size in `class_sizes_nyu_v1.csv` (the schedule script checks this).
- 7 distances per object (user decision 2026-11-08, adds two within-reach distances): **0.30, 0.40, 0.50, 0.75, 1.00, 1.50, 2.00 m** → 28 placements (P01–P28), one object at a time, nearest to farthest; then 5 empty placements (E01–E05, no object in view).
- Per placement: 2 s of video, every 3rd frame saved as JPEG (about 15–20 frames at the webcam's frame rate).
- Schedule: `data/edge_dataset/owncheck/schedule.csv` (written 2026-11-08). Recordings: `data/edge_dataset/owncheck/<session>/<placement>/a<attempt>/`, log `placements.csv` (gitignored).

## Distance convention
**Distance = horizontal tape distance from the point directly under the camera lens to the object's centre**, measured along the camera's viewing direction. With the camera level and the object centred on the screen's centre line, this equals the object's depth along the optical axis, the same quantity as NYU's `distance_m` (Kinect depth, Z).

## Setup (once, before P01)
1. **Camera:** the calibrated laptop webcam (`edge_calib/camera_0_640x480_2026-11-07.json`), 640 × 480. Don't change the screen angle or any camera setting after levelling.
2. **Level:** put a phone level app on the back of the laptop lid (or against the camera bezel). Pitch and roll ≈ 0° (lid vertical). Note the reading in `SETUP.md`.
3. **Fix:** tape the laptop base to the end of the table so it can't slide or turn.
4. **Mark the point under the lens:** hang a string with a small weight (or hold a set square) from the lens down to the table; mark that point with tape. All distances start there.
5. **Tape line:** lay the tape measure on the table from that mark straight ahead along the centre line the recorder shows (cyan vertical line = the camera's optical centre). Put small tape marks at 0.30, 0.40, 0.50, 0.75, 1.00, 1.50 and 2.00 m.
6. **Object height (important for 0.30–0.50 m):** the camera sees only about ±0.136 m above and below lens height at 0.30 m (vertical half-angle atan(240 / 530.6) ≈ 24°, from the calibration). Objects standing on the table, 20–25 cm below a laptop webcam, will be cut off at close range. **Put a stand (a box or a stack of books) under the objects so each object's centre is roughly at lens height, and use the same stand at every distance.** Don't tilt the camera down instead (then the tape distance is no longer the depth).
7. **Measure** (tape, write in `SETUP.md` and give to the recorder): lens height above the floor, height of the surface the objects stand on (top of the stand) above the floor.
8. **Lighting:** room lights on, no strong light directly behind the objects. Keep it the same for the whole session.

## Per placement
1. The recorder shows the next row, e.g. `P01  bottle  0.30 m`.
2. Place the object: **centre** on the tape mark, upright, front facing the camera (bottle and cup upright, label/handle side as it falls; book standing upright, cover facing the camera; remote standing on its end, buttons facing the camera, propped from behind if needed, prop out of view if possible). Its centre should sit on the cyan centre line.
3. Look at the live box (YOLO26n, green). **If the red bar "OBJECT CUT OFF AT IMAGE EDGE" appears, move or turn the object (or adjust the stand) until it goes away.** "target not detected" is information only; record anyway (detection at distance is part of what we measure).
4. Step out of view and keep still. Press **SPACE** (2 s recording).
5. Mistake (object moved, someone walked in)? Press **R**: the last placement is recorded again as a new attempt (the old frames stay; the latest attempt counts).
6. Object can't be placed (e.g. doesn't stand at all)? Press **S** to skip; tell Claude why, so the reason goes in the README.
7. **Empty placements E01–E05:** remove all four objects (stand may stay), step out of view, press SPACE. Vary nothing else. Any detection here is counted as a false positive later.
8. **Q** saves and quits; running the command again resumes at the first not-done placement.

## After recording
- Claude runs `autolabel.py` (YOLO26n boxes), then the user reviews frame 1 of each of the 28 object placements with `review_boxes.py` (A accept / D redraw / X unusable).
- Caveats to keep: one camera, one room, one session, 4 objects; distances by tape (± about 1 cm, an estimate); the stand changes the background compared with objects on a table.

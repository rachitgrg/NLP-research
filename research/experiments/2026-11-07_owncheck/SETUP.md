# Own-camera check: camera setup (prepared 2026-11-07, used in M3)

Setup note for the own-camera check (`paper_notes/WORK.md` M3). The recording protocol (`PROTOCOL.md`) is added in M3. Fill in the blanks on the day; leave a value blank rather than guess it.

## Camera
- Camera: the calibrated laptop camera from M1 (`module3_edge/edge_calib/camera_<index>_640x480_<date>.json`). Same resolution as the calibration (640 × 480); the recorder refuses any other size.
- Level: check with a phone level app (pitch and roll ≈ 0°) before the first placement and after any bump. If it moved, re-level and note the placement id.
- Fixed: tape the laptop (or camera) down at the end of a table so it can't slide or tilt between placements.
- Don't touch focus or zoom settings between calibration and recording; if the camera has autofocus, note it.

## Measurements to record (tape measure, cm)

| Field | Value | Notes |
|---|---|---|
| Date / session name | 2026-11-09, S1 (17:58–18:14) | |
| Calibration file | `module3_edge/edge_calib/camera_0_640x480_2026-11-07.json` | |
| Camera lens height above the floor | 26 cm (as entered in the recorder, `--camera-height-m 0.26`) | reference surface as the user measured it; the camera stood on a bed (seen in the frames) |
| Table (surface) height above the floor | 12 cm (`--surface-height-m 0.12`, top of the stand) | objects stand on this surface; same reference as the lens height |
| Camera lens height above the table surface | 14 cm (26 − 12, computed, not measured directly) | = lens height − table height, or measure directly |
| Level check (app reading, pitch / roll) | 0° (user, phone level app) | |
| Room and lighting | indoor room, daylight, early evening (from the frames; not described by the user) | e.g. "hostel room, ceiling light + window, afternoon" |

## Distance convention
Distance = horizontal tape distance from the point on the table directly under the camera lens to the **centre** of the object (see `PROTOCOL.md` in M3).

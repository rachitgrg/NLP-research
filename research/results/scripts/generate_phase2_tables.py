# generate_phase2_tables.py
# Paper tables 12-16 for phase 2 (TinyReach), WORK.md M10 step 1:
#   table_12  EXP-15 detector comparison (val2017-49, size, CPU latency, NYU <= 2 m, OwnCheck)
#   table_13  EXP-14 (+ EXP-20 if run) distance: overall, per band, per class, leave-one-class-out
#   table_14  EXP-16 chip fit on the Grove Vision AI V2 (Vela estimates, int8 accuracy)
#   table_15  EXP-17 end-to-end sessions (only once analysed)
#   table_16  EXP-18 blindfolded pilot (only once analysed)
# Inputs are the frozen files in research/experiments/ (latest matching file
# unless given), never the live module folders.  A table whose experiment has
# not produced its file yet is skipped (printed), never filled with guesses.
# Existing table files are never silently replaced: identical content is left
# alone, different content needs --replace (ask first) or --out <scratch>.
# Usage (project root): .\.venv\Scripts\python research\results\scripts\generate_phase2_tables.py [--out <folder>] [--replace]
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "research" / "experiments"
DIRS = {
    "detectors": EXP / "2026-11-10_detector_comparison",
    "distance": EXP / "2026-11-10_distance_model",
    "head": EXP / "2026-11-14_distance_head",
    "chip": EXP / "2026-11-12_chip_fit",
    "sessions": EXP / "2026-11-14_end_to_end_edge",
    "pilot": EXP / "2026-11-14_blindfolded_pilot",
}
DETECTOR_ORDER = ["pico_224", "pico_320", "yolo26n_224", "yolo26n_320", "yolo26n_640", "yolov8n_640", "ssdlite320",
                  "frcnn_mnv3_320", "frcnn_r50_v2"]
SETS = [("nyu_test_outline_49", "NYU-Edge v1 test, 49 classes, outline boxes"), ("nyu_test_yolo", "NYU test, YOLO26n boxes"),
        ("owncheck", "OwnCheck v1 (own camera)"), ("owncheck_without_0.30", "OwnCheck without 0.30 m")]
METHODS = [("B0_area", "B0 area rule"), ("B2_prior_best", "B2 pinhole prior"), ("ours_plain_none", "ours (no guard)"),
           ("ours_plain_prior", "ours + guard")]


def latest(folder: Path, pattern: str) -> Path | None:
    files = sorted(folder.glob(pattern)) if folder.is_dir() else []
    return files[-1] if files else None


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(v, nd: int = 3) -> str:
    if v in (None, ""):
        return "–"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{x:.{nd}f}"


def md(headers: list[str], rows: list[list], notes: list[str] = ()) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    if notes:
        out += [""] + list(notes)
    return "\n".join(out) + "\n"


# ── table 12: detectors ───────────────────────────────────────
def table_12(det_csv: Path, prof_csv: Path, dd_jsons: list[Path]) -> str:
    acc = {r["model"]: r for r in read_csv(det_csv) if r["label_set"] == "edge49"}
    prof = {r["model"]: r for r in read_csv(prof_csv)}
    near = {}
    for p in dd_jsons:
        near.update(json.loads(p.read_text(encoding="utf-8"))["summary"])
    rows = []
    for m in [x for x in DETECTOR_ORDER if x in acc] + [x for x in acc if x not in DETECTOR_ORDER]:
        a, p, n = acc[m], prof.get(m, {}), near.get(m, {})
        rows.append([m, f"{int(float(p['params'])):,}" if p.get("params") else "–", f(p.get("gflops"), 2),
                     f(p.get("cpu1t_end_to_end_ms"), 1), f(a["map50"]), f(a["map50_95"]), f(a["recall_at_0.25"]),
                     f(n.get("nyu_rate_le_2m")), f(n.get("owncheck_frames_found")),
                     n.get("owncheck_placements_found", "–")])
    return md(["Model", "Params", "GFLOPs", "CPU 1 thr ms", "mAP50", "mAP50-95", "R@0.25", "NYU ≤ 2 m @0.25",
               "OwnCheck frames @0.25", "Placements (of 28)"], rows,
              [f"Sources: `{det_csv.name}`, `{prof_csv.name}`, " + ", ".join(f"`{p.name}`" for p in dd_jsons) + " (EXP-15).",
               "GFLOPs: FlopCounterMode on a 640 × 480 frame after the model's resize; latency end to end, batch 1, median of 50.",
               "Training data differ (stock models: COCO 2017, 80 classes; pico-A: 96.7 K images, 49 classes, from scratch)."])


# ── table 13: distance ────────────────────────────────────────
def table_13(eval_json: Path, eval_csv: Path, loco_csv: Path, head_json: Path | None) -> str:
    summ = json.loads(eval_json.read_text(encoding="utf-8"))["summary"]
    parts = ["**(a) Overall**", ""]
    rows = []
    for s, label in SETS:
        for m, ml in METHODS:
            r = summ.get(s, {}).get(m)
            if r:
                rows.append([label, ml, r["n"], f(r["mae_m"]), f(r["median_ae_m"]), f(r["absrel"]), f(r["delta_1_25"]),
                             f(r.get("reach_f1")), f(r.get("bucket_acc"))])
    parts.append(md(["Set", "Method", "n", "MAE m", "Median AE m", "AbsRel", "δ<1.25", "Reach F1", "Bucket acc"], rows))
    long = read_csv(eval_csv)
    band_rows = [[r["set"], r["group"], next((ml for m, ml in METHODS if m == r["method"]), r["method"]), r["n"], f(r["mae_m"])]
                 for r in long if r["group_type"] == "band" and r["set"] in ("nyu_test_outline_49", "owncheck")
                 and r["method"] in ("B2_prior_best", "ours_plain_prior")]
    parts += ["**(b) Per distance band**", "", md(["Set", "Band (m)", "Method", "n", "MAE m"], band_rows)]
    cls = {}
    for r in long:
        if r["group_type"] == "class" and r["set"] == "nyu_test_outline_49" and r["method"] in ("B2_prior_best", "ours_plain_prior"):
            cls.setdefault(r["group"], {})[r["method"]] = r
    cls_rows = [[c, v["ours_plain_prior"]["n"], f(v["B2_prior_best"]["mae_m"]), f(v["ours_plain_prior"]["mae_m"])]
                for c, v in sorted(cls.items(), key=lambda kv: -int(kv[1]["ours_plain_prior"]["n"]))
                if "B2_prior_best" in v and "ours_plain_prior" in v]
    parts += ["**(c) Per class, NYU test (49 classes present)**", "", md(["Class", "n", "MAE B2", "MAE ours + guard"], cls_rows)]
    loco = {}
    for r in read_csv(loco_csv):
        loco.setdefault(r["held_out_class"], {})[r["method"]] = r
    lrows = []
    for c, v in sorted(loco.items()):
        b2, held = v.get("B2_prior_best"), v.get("ours_plain_held_out")
        full = next((v[k] for k in v if k not in ("B2_prior_best", "ours_plain_held_out")), None)
        if b2 and held:
            lrows.append([c, held["n"], f(b2["mae_m"]), f(held["mae_m"]), f(full["mae_m"]) if full else "–"])
    parts += ["**(d) Leave one class out (NYU test)**", "", md(["Held-out class", "n", "MAE B2", "MAE held-out model", "MAE full model"], lrows)]
    if head_json is not None:
        hs = json.loads(head_json.read_text(encoding="utf-8"))["summary"]
        hrows = []
        for s, label in [("nyu_test_outline_49", "NYU test, 49 classes"), ("owncheck", "OwnCheck v1"),
                         ("owncheck_frames", "OwnCheck, all frames")]:
            for m, ml in (("B2_prior_best", "B2 pinhole"), ("ours_plain_prior", "geometry only (M5) + guard"),
                          ("ours_feat_prior", "feature head (EXP-20) + guard")):
                r = hs.get(s, {}).get(m)
                if r:
                    hrows.append([label, ml, r["n"], f(r["mae_m"]), f(r["absrel"]), f(r.get("delta_1_25")), f(r.get("reach_f1"))])
        parts += ["**(e) Geometry only vs feature-aware head (EXP-20)**", "",
                  md(["Set", "Method", "n", "MAE m", "AbsRel", "δ<1.25", "Reach F1"], hrows)]
    parts.append(f"Sources: `{eval_json.name}`, `{eval_csv.name}`, `{loco_csv.name}` (EXP-14)"
                 + (f", `{head_json.name}` (EXP-20)" if head_json else "") + ". Metrics: WORK.md Appendix A. "
                 "Trained and tested on NYU's Kinect camera and scenes; OwnCheck: 4 objects, one room.")
    return "\n".join(parts) + "\n"


# ── table 14: chip fit ────────────────────────────────────────
def table_14(chip_csv: Path, dist_int8: Path | None) -> str:
    rows = [[r["model"], f"{int(r['params']):,}", r["npu_ops"] + " / " + r["cpu_ops"], f(r["sram_kib"], 0), f(r["flash_kib"], 0),
             f(r["vela_ms"], 1), f(r["map50_95_onnx_fp32"]), f(r["map50_95_tflite_int8"]), f(r["nyu_le2m_onnx_fp32"]),
             f(r["nyu_le2m_tflite_int8"])] for r in read_csv(chip_csv)]
    notes = [f"Source: `{chip_csv.name}` (EXP-16). Vela 5.2.0, ethos-u55-64, Himax config; latency = Vela estimate, NPU only, no board run."]
    if dist_int8 is not None:
        d = json.loads(dist_int8.read_text(encoding="utf-8"))["results"]
        notes.append("Distance MLP MAE fp32 → int8: " + "; ".join(
            f"{k} {v['pytorch_fp32']['mae_m']:.3f} → {v['tflite_int8']['mae_m']:.3f} m" for k, v in d.items())
            + f" (`{dist_int8.name}`).")
    return md(["Model", "Params", "NPU / CPU ops", "SRAM KiB", "Flash KiB", "Vela ms", "mAP50-95 fp32", "mAP50-95 int8",
               "NYU ≤ 2 m fp32", "NYU ≤ 2 m int8"], rows, notes)


# ── tables 15–16: M9 ──────────────────────────────────────────
def table_15(sessions_json: Path) -> str:
    s = json.loads(sessions_json.read_text(encoding="utf-8"))["summary"]
    rows = [[k, v["sessions"], v["arrived"], v["guidance_ok"], f(v["median_first_sighting_s"], 1), f(v["median_arrival_s"], 1),
             f(v["median_distance_at_arrival_m"], 2), f(v["max_distance_at_arrival_m"], 2)] for k, v in s.items()]
    return md(["Group", "Sessions", "Arrived", "Guidance OK", "Median first sighting s", "Median arrival s",
               "Median tape distance at arrival m", "Max"], rows,
              [f"Source: `{sessions_json.name}` (EXP-17); edge profile, network off, one attempt each."])


def table_16(pilot_json: Path) -> str:
    s = json.loads(pilot_json.read_text(encoding="utf-8"))["summary"]
    rows = [[c, v["participants"], v["trials"], f(v["median_time_to_touch_s"], 1), f(v["success_rate"], 2),
             f(v["mean_wrong_reaches"], 2), f(v["median_rating"], 1)] for c, v in s["by_condition"].items()]
    w = s["wilcoxon"]
    test = w if isinstance(w, str) else f"Wilcoxon signed-rank n = {w['n']}, W = {w['statistic']:.1f}, p = {w['p_value']:.3f}"
    return md(["Condition", "Participants", "Trials", "Median time to touch s", "Success ≤ 60 s", "Mean wrong reaches",
               "Median rating 1–5"], rows,
              [f"A = direction only, area arrival; B = direction + distance. Paired median B − A: "
               f"{f(s['median_paired_diff_B_minus_A_s'], 1)} s. {test}.",
               f"Source: `{pilot_json.name}` (EXP-18). Blindfolded sighted participants; not evidence of benefit for blind users."])


def write(tables_dir: Path, name: str, text: str, replace: bool) -> str:
    path = tables_dir / name
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return f"unchanged {name}"
        if not replace:
            return f"REFUSED {name}: exists with different content (use --replace after asking, or --out)"
    path.write_text(text, encoding="utf-8")
    return f"wrote {name}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase-2 paper tables 12-16 (WORK.md M10).")
    ap.add_argument("--out", type=Path, default=None, help="write into <out>/tables instead of research/results/tables")
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args(argv)
    tables_dir = (args.out or ROOT / "research" / "results") / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    d = DIRS
    jobs = []
    det, prof = latest(d["detectors"], "detectors_20*_merged.csv"), latest(d["detectors"], "profile_20*_merged.csv")
    dd = sorted(d["detectors"].glob("detection_distance_conf0.25_*.json"))     # all runs; newer override older
    if det and prof:
        jobs.append(("table_12_detectors_exp15.md", lambda: table_12(det, prof, dd)))
    ev_json, ev_csv, loco = (latest(d["distance"], p) for p in ("distance_eval_*.json", "distance_eval_*.csv", "loco_*.csv"))
    if ev_json and ev_csv and loco:
        jobs.append(("table_13_distance_exp14.md", lambda: table_13(ev_json, ev_csv, loco, latest(d["head"], "distance_head_eval_*.json"))))
    chip = latest(d["chip"], "chip_fit_*.csv")
    if chip:
        jobs.append(("table_14_chip_fit_exp16.md", lambda: table_14(chip, latest(d["chip"], "distance_int8_*.json"))))
    for name, key, pat, fn in (("table_15_sessions_exp17.md", "sessions", "sessions_analysis_*.json", table_15),
                               ("table_16_pilot_exp18.md", "pilot", "pilot_analysis_*.json", table_16)):
        p = latest(d[key], pat)
        if p:
            jobs.append((name, lambda p=p, fn=fn: fn(p)))
        else:
            print(f"skipped {name}: no {pat} in {d[key].relative_to(ROOT)} yet")
    for name, make in jobs:
        print(write(tables_dir, name, make(), args.replace))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

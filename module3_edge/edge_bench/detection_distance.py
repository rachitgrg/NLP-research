# edge_bench/detection_distance.py
# ─────────────────────────────────────────────────────────────
# Module 3 – what each detector means for finding and ranging objects
# (WORK.md M6 step 5, EXP-15; input for D-30).
#
# NYU-Edge v1 test (654 images): every detector, confidence ≥ --conf
# (default 0.25, the app's operating point; pico-A's scores run lower,
# so the final run also reports 0.10); detections matched to the 49-class outline
# instances (same class, IoU ≥ 0.5, one-to-one).
#   detection rate per class × distance band, and at ≤ 2 m (D-30 rule)
#   distance MAE of the matched boxes: pinhole B2 and the M5 model (plain,
#   close-range guard "prior"), on each detector's own matches and on the
#   instances every detector matched (fair comparison)
# OwnCheck v1 object frames (594): per frame the detector's target-class
# box nearest the centre column (autolabel's rule), confidence ≥ 0.25.
#   frames found per placement; "found" = in ≥ 1 frame; distance MAE
#
# Output (never overwrites): research/experiments/2026-11-10_detector_comparison/
#   detection_rate_nyu_<stamp>.csv     model, class, band, instances, detected
#   detection_owncheck_<stamp>.csv     model, placement, class, distance, frames, found
#   detection_distance_<stamp>.csv     model, set, subset, n, MAE B2 / ours
#   detection_distance_<stamp>.json    summary, D-30 inputs, settings
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_bench\detection_distance.py --pico <best.pt> [--models ...]
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_bench.evaluate_detectors import OUT_DIR, _write_csv, build, model_specs, pico_weights, r4a_weights  # noqa: E402
from edge_config.config import NYU_EDGE_DIR, NYU_EDGE_VERSION_DIR, OWNCHECK_DIR, SIZE_TABLE_PATH, distance_band  # noqa: E402
from edge_distance import rows as R  # noqa: E402
from edge_distance.features import SizeTable  # noqa: E402

APP_CONF = 0.25
NEAR_M = 2.0                     # D-30: detection rate for instances at ≤ 2 m


# ── pure helpers (tested) ─────────────────────────────────────
def rate_table(model: str, insts_by_img: dict[str, list[dict]], dets_by_img: dict[str, list[dict]]) -> list[dict]:
    """Detected / total per (class, band) for one model (dets already at the operating confidence)."""
    counts: dict[tuple[str, str], list[int]] = {}
    for img, inst in insts_by_img.items():
        matched = {i for i, _, _ in R.match_detections(inst, dets_by_img.get(img, []))}
        for i, x in enumerate(inst):
            c = counts.setdefault((x["edge_class"], distance_band(x["distance"])), [0, 0])
            c[0] += 1
            c[1] += int(i in matched)
    return [{"model": model, "class_name": k[0], "band": k[1], "instances": v[0], "detected": v[1]}
            for k, v in sorted(counts.items())]


def near_rate(rows: list[dict], model: str) -> float:
    """Detection rate over instances at ≤ NEAR_M (bands below 2 m)."""
    near_bands = {distance_band(d) for d in (0.3, 0.6, 1.0, 1.5, 2.0)}
    sel = [r for r in rows if r["model"] == model and r["band"] in near_bands]
    tot = sum(r["instances"] for r in sel)
    return sum(r["detected"] for r in sel) / tot if tot else float("nan")


def own_pick(dets: list[dict], class_name: str, cx: float) -> dict | None:
    """Autolabel's rule: target-class box nearest the centre column (ties → higher confidence)."""
    from edge_data.autolabel import pick_target

    return pick_target(dets, class_name, cx)[0]


def distance_preds(rows: dict, model) -> tuple[np.ndarray, np.ndarray]:
    """(B2 pinhole, ours plain with the "prior" guard) for a row set."""
    from edge_distance.model import apply_guard

    feats, prior = R.features(rows)
    return prior, apply_guard(prior, model.predict(feats, prior), "prior")


# ── main ──────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Detection rate and distance error per detector (NYU test, OwnCheck).")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--pico", default=None)
    ap.add_argument("--r4a", default=None, help="run-4a fine-tuned weights (adds r4a_320)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=APP_CONF, help="operating confidence")
    ap.add_argument("--distance-runs", default=None, help="M5 run stamp (default: latest)")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: the EXP-15 folder; use a scratch folder for smoke tests)")
    ap.add_argument("--export-dir", type=Path, default=None,
                    help="edge_export/out/<stamp> (adds the grove_<model>_<variant> board models, EXP-16)")
    args = ap.parse_args(argv)
    out_dir = args.out or OUT_DIR

    import cv2

    from edge_distance.eval_distance import latest_runs, load_model

    r4a = r4a_weights(args.r4a, bool(args.models and "r4a_320" in args.models))
    names = [n for n in (args.models or list(model_specs(None, args.export_dir, r4a))) if n != "best15_640"]   # 15 classes only
    pico = pico_weights(args.pico, any(n.startswith("pico") for n in names))
    specs = model_specs(pico, args.export_dir, r4a)
    sizes = SizeTable.load(SIZE_TABLE_PATH)
    runs = latest_runs(args.distance_runs)
    dmodel = load_model(runs["plain"])
    device = "cpu" if args.device == "cpu" else (f"cuda:{args.device}" if args.device.isdigit() else args.device)

    insts = R.nyu_instances_49()
    nyu_imgs = sorted(insts)                                       # images with ≥ 1 instance of the 49
    with open(NYU_EDGE_VERSION_DIR / "splits.csv", newline="", encoding="utf-8") as f:
        all_test = sorted(r["image_index"] for r in csv.DictReader(f) if r["split"] == "test")
    own_v1 = OWNCHECK_DIR / "v1"
    with open(own_v1 / "placements_v1.csv", newline="", encoding="utf-8") as f:
        placements = {r["placement_id"]: r for r in csv.DictReader(f) if r["usable"] == "1"}
    with open(own_v1 / "frames_v1.csv", newline="", encoding="utf-8") as f:
        frames = [r for r in csv.DictReader(f) if r["placement_id"] in placements]
    own_cam = R.owncheck_camera(own_v1)
    calib = json.loads((own_v1 / Path(next(iter(placements.values()))["calib_file"]).name).read_text(encoding="utf-8"))
    cx = float(calib["cx"])

    rate_rows, own_rows, dist_rows, matched_keys, nyu_rows_by_model, summary = [], [], [], {}, {}, {}
    for name in names:
        spec = specs[name]
        print(f"{name} …", flush=True)
        det = build(spec, device if spec["kind"] == "torchvision" else args.device)
        dets = {}
        for img in all_test:
            out = det.detect(cv2.imread(str(NYU_EDGE_DIR / "images" / f"{int(img):04d}.png")))
            dets[img] = [d for d in out if d["confidence"] >= args.conf]
        rows_m = rate_table(name, insts, dets)
        rate_rows += rows_m
        nyu_rows, match = R.nyu_detector_rows_from(dets, sizes)
        nyu_rows_by_model[name] = nyu_rows
        matched_keys[name] = set(nyu_rows["key"])
        b2, ours = distance_preds(nyu_rows, dmodel)
        t = nyu_rows["distance"]
        dist_rows.append({"model": name, "set": "nyu_test", "subset": "own_matches", "n": len(t),
                          "mae_b2_m": float(np.mean(np.abs(b2 - t))), "mae_ours_m": float(np.mean(np.abs(ours - t)))})
        # OwnCheck frames
        recs, found = [], {}
        for fr in frames:
            pl = placements[fr["placement_id"]]
            out = [d for d in det.detect(cv2.imread(str(OWNCHECK_DIR / fr["frame_path"]))) if d["confidence"] >= args.conf]
            pick = own_pick(out, pl["class_name"], cx)
            f = found.setdefault(fr["placement_id"], [0, 0])
            f[0] += 1
            if pick is not None:
                f[1] += 1
                recs.append({"box": pick["bbox"], "edges": R._own_edges(pick["bbox"], own_cam),
                             "conf": pick["confidence"], "distance": float(pl["distance_m"]),
                             "cls": pl["class_name"], "edge_class": pl["class_name"], "split": "owncheck_frames",
                             "key": fr["frame_path"]})
        for pid, (n_fr, n_found) in sorted(found.items()):
            pl = placements[pid]
            own_rows.append({"model": name, "placement_id": pid, "class_name": pl["class_name"],
                             "distance_m": pl["distance_m"], "frames": n_fr, "frames_found": n_found,
                             "found": int(n_found > 0)})
        if recs:
            orow = R.make_rows(recs, sizes, "edge49", own_cam)
            b2o, ourso = distance_preds(orow, dmodel)
            to = orow["distance"]
            dist_rows.append({"model": name, "set": "owncheck_frames", "subset": "own_matches", "n": len(to),
                              "mae_b2_m": float(np.mean(np.abs(b2o - to))), "mae_ours_m": float(np.mean(np.abs(ourso - to)))})
        mine = [r for r in own_rows if r["model"] == name]
        summary[name] = {
            "nyu_rate_le_2m": near_rate(rate_rows, name),
            "nyu_rate_all": sum(r["detected"] for r in rows_m) / sum(r["instances"] for r in rows_m),
            "nyu_matched": match["matched"], "nyu_instances_49": match["instances_49"],
            "owncheck_frames_found": sum(r["frames_found"] for r in mine) / sum(r["frames"] for r in mine),
            "owncheck_placements_found": sum(r["found"] for r in mine),
            "owncheck_all_4_objects_found_le_2m": all(r["found"] for r in mine if float(r["distance_m"]) <= NEAR_M),
            "owncheck_missed_placements": [r["placement_id"] for r in mine if not r["found"]],
        }
        print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary[name].items()}, flush=True)

    common = set.intersection(*matched_keys.values()) if matched_keys else set()
    for name, rws in nyu_rows_by_model.items():
        sub = R.subset(rws, np.array([k in common for k in rws["key"]], dtype=bool))
        if len(sub["distance"]):
            b2, ours = distance_preds(sub, dmodel)
            t = sub["distance"]
            dist_rows.append({"model": name, "set": "nyu_test", "subset": "matched_by_all_models", "n": len(t),
                              "mae_b2_m": float(np.mean(np.abs(b2 - t))), "mae_ours_m": float(np.mean(np.abs(ours - t)))})

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"conf{args.conf:g}_{stamp}"
    paths = {k: out_dir / f"{k}_{tag}.csv" for k in ("detection_rate_nyu", "detection_owncheck", "detection_distance")}
    if any(p.exists() for p in paths.values()):
        raise SystemExit("output exists")
    _write_csv(paths["detection_rate_nyu"], rate_rows)
    _write_csv(paths["detection_owncheck"], own_rows)
    _write_csv(paths["detection_distance"], dist_rows)
    meta = {"script": "module3_edge/edge_bench/detection_distance.py", "date": dt.datetime.now().isoformat(timespec="seconds"),
            "pico_weights": str(pico) if pico else "", "export_dir": str(args.export_dir) if args.export_dir else "",
            "conf": args.conf, "near_m": NEAR_M,
            "distance_model": runs["plain"].name, "distance_method": "plain MLP, close-range guard 'prior'",
            "nyu": "NYU-Edge v1 test, 49-class instances, IoU >= 0.5 one-to-one", "owncheck": "OwnCheck v1 object frames",
            "common_matched_instances": len(common), "summary": summary,
            "files": {k: p.name for k, p in paths.items()}}
    (out_dir / f"detection_distance_{tag}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {paths['detection_distance']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

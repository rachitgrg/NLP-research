# edge_export/chip_fit_report.py
# ─────────────────────────────────────────────────────────────
# Module 3 – chip-fit report for the Grove Vision AI V2 (WORK.md M7
# step 4, D-31, EXP-16).
#
# Inputs
#   edge_export/out/<stamp>/manifest.json   export_models.py (files, Vela)
#   detectors_<stamp>.csv                   evaluate_detectors.py
#                                           --export-dir … (val2017, 49 cl.)
#   detection_distance_conf0.25_<stamp>.json detection_distance.py
#                                           --export-dir … (NYU ≤ 2 m)
#   distance_int8_<stamp>.json              distance_int8.py
# Board budget (D-31, grove.py): ≈ 2,432 KiB SRAM for the Vela arena,
# 16 MiB flash for weights, ≤ 200 ms per frame (Vela estimate, NPU only).
#
# Output (never overwrites): research/experiments/2026-11-12_chip_fit/
#   chip_fit_<stamp>.md / .csv
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_export\chip_fit_report.py --export-dir edge_export\out\<stamp>
#       --detectors <csv> --detection-distance <json> --distance-int8 <json>
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_export.grove import (  # noqa: E402
    GROVE_FLASH_KIB, GROVE_INPUT_HW, GROVE_SRAM_KIB, LATENCY_TARGET_MS, VELA_ACCELERATOR,
)

OUT_DIR = Path(__file__).resolve().parents[2] / "research" / "experiments" / "2026-11-12_chip_fit"
SOURCES = {
    "HX6538 SRAM / flash / clocks": "https://www.cnx-software.com/2024/01/19/16-grove-vision-ai-v2-module-features-wiseeye2-hx6538-arm-cortex-m55-ethos-u55-ai-microcontroller/",
    "Grove Vision AI V2 wiki": "https://wiki.seeedstudio.com/grove_vision_ai_v2a/",
    "Vela config (ethos-u55-64, himax_vela.ini)": "https://github.com/HimaxWiseEyePlus/YOLOv8_on_WE2",
    "Latency target": "user decision 2026-11-12 (D-31)",
}


def fits(vela: dict) -> dict:
    """Fit checks against the D-31 budget."""
    return {"sram_ok": vela["sram_kib"] <= GROVE_SRAM_KIB, "flash_ok": vela["flash_kib"] <= GROVE_FLASH_KIB,
            "latency_ok": vela["inference_ms"] <= LATENCY_TARGET_MS,
            "all_npu": vela.get("cpu_ops") == 0}


def detector_rows(manifest: dict, det_csv: Path | None, dd_json: Path | None) -> list[dict]:
    acc = {}
    if det_csv:
        with open(det_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["label_set"] == "edge49":
                    acc[r["model"]] = r
    near = json.loads(dd_json.read_text(encoding="utf-8"))["summary"] if dd_json else {}
    rows = []
    for name, m in manifest["models"].items():
        if "names" not in m:
            continue
        v = m["vela"]
        row = {"model": name, "classes": len(m["names"]), "params": m["params"],
               "int8_tflite_bytes": m["files"]["tflite_int8"]["bytes"], "vela_tflite_bytes": m["files"]["vela_tflite"]["bytes"],
               "macs": v.get("macs"), "npu_ops": v.get("npu_ops"), "cpu_ops": v.get("cpu_ops"),
               "sram_kib": round(v["sram_kib"], 1), "flash_kib": round(v["flash_kib"], 1),
               "vela_ms": round(v["inference_ms"], 1), "vela_fps": round(v["fps"], 1), **fits(v)}
        for variant in ("onnx_fp32", "tflite_fp32", "tflite_int8"):
            a = acc.get(f"grove_{name}_{variant}")
            if a:
                row[f"map50_95_{variant}"] = round(float(a["map50_95"]), 4)
                row[f"map50_{variant}"] = round(float(a["map50"]), 4)
            s = near.get(f"grove_{name}_{variant}")
            if s:
                row[f"nyu_le2m_{variant}"] = round(s["nyu_rate_le_2m"], 3)
                row[f"owncheck_frames_{variant}"] = round(s["owncheck_frames_found"], 3)
        rows.append(row)
    return rows


def markdown(manifest: dict, rows: list[dict], dist: dict | None, inputs: dict) -> str:
    h, w = GROVE_INPUT_HW
    out = [f"# Chip fit: Grove Vision AI V2 ({dt.date.today().isoformat()})", "",
           f"Board budget (D-31): SRAM arena ≤ {GROVE_SRAM_KIB} KiB, weights in {GROVE_FLASH_KIB // 1024} MiB flash, "
           f"≤ {LATENCY_TARGET_MS:.0f} ms per frame. Vela {VELA_ACCELERATOR}, Himax config; input {h} × {w} int8.",
           "**Latency is Vela's estimate for the NPU only** (no camera, preprocessing, NMS or distance features)."]
    if rows:
        out += ["", "| Model | Params | int8 file | Vela file | NPU / CPU ops | SRAM KiB | Flash KiB | Vela ms (FPS) | Fits |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            ok = all(r[k] for k in ("sram_ok", "flash_ok", "latency_ok", "all_npu"))
            out.append(f"| {r['model']} | {r['params']:,} | {r['int8_tflite_bytes']:,} B | {r['vela_tflite_bytes']:,} B | "
                       f"{r['npu_ops']} / {r['cpu_ops']} | {r['sram_kib']} | {r['flash_kib']} | {r['vela_ms']} ({r['vela_fps']}) | "
                       f"{'yes' if ok else 'no'} |")
        out += ["", "Accuracy at the board's input (fixed 256 × 320 letterbox, one-to-many head + NMS):", "",
                "| Model | mAP50-95 ONNX fp32 | TFLite fp32 | TFLite int8 | NYU ≤ 2 m @0.25 fp32 → int8 | OwnCheck frames fp32 → int8 |",
                "|---|---|---|---|---|---|"]
        for r in rows:
            out.append(f"| {r['model']} | {r.get('map50_95_onnx_fp32', '–')} | {r.get('map50_95_tflite_fp32', '–')} | "
                       f"{r.get('map50_95_tflite_int8', '–')} | {r.get('nyu_le2m_onnx_fp32', '–')} → {r.get('nyu_le2m_tflite_int8', '–')} | "
                       f"{r.get('owncheck_frames_onnx_fp32', '–')} → {r.get('owncheck_frames_tflite_int8', '–')} |")
    for key, label in (("distance", "Distance MLP (M5)"), ("feature_head", "Feature-aware head (EXP-20)")):
        dm = manifest["models"].get(key)
        if not dm:
            continue
        v = dm["vela"]
        out += ["", f"{label}: {dm['params']:,} params, Vela {v['inference_ms']:.3f} ms, SRAM {v['sram_kib']:.1f} KiB, "
                    f"flash {v['flash_kib']:.1f} KiB, NPU ops {v.get('npu_ops')}, CPU ops {v.get('cpu_ops')}."]
        dres = dist.get("results" if key == "distance" else "feature_head_results") if dist else None
        if dres:
            out += ["", "| Set | n | MAE fp32 (m) | MAE TFLite fp32 | MAE int8 | max |Δ| int8 vs fp32 (m) | pinhole B2 |",
                    "|---|---|---|---|---|---|---|"]
            for s, r in dres.items():
                out.append(f"| {s} | {r['n']} | {r['pytorch_fp32']['mae_m']:.3f} | {r['tflite_fp32']['mae_m']:.3f} | "
                           f"{r['tflite_int8']['mae_m']:.3f} | {r['tflite_int8']['max_abs_diff_to_fp32_m']:.3f} | "
                           f"{r['pinhole_B2_mae_m']:.3f} |")
    out += ["", "Inputs: " + ", ".join(f"`{k}` = {v}" for k, v in inputs.items()), "", "Sources:"]
    out += [f"- {k}: {v}" for k, v in SOURCES.items()]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Chip-fit report for the Grove V2 (EXP-16).")
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--detectors", type=Path, default=None)
    ap.add_argument("--detection-distance", type=Path, default=None)
    ap.add_argument("--distance-int8", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    manifest = json.loads((args.export_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = detector_rows(manifest, args.detectors, args.detection_distance)
    dist = json.loads(args.distance_int8.read_text(encoding="utf-8")) if args.distance_int8 else None
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    md, cv = args.out / f"chip_fit_{stamp}.md", args.out / f"chip_fit_{stamp}.csv"
    if md.exists() or cv.exists():
        raise SystemExit("output exists")
    inputs = {"export_dir": args.export_dir.name, "detectors": getattr(args.detectors, "name", None),
              "detection_distance": getattr(args.detection_distance, "name", None),
              "distance_int8": getattr(args.distance_int8, "name", None)}
    md.write_text(markdown(manifest, rows, dist, inputs), encoding="utf-8")
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(cv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

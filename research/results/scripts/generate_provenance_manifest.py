# generate_provenance_manifest.py
# F1 Provenance Manifest: maps every manuscript section / table / metric group
# to its exact canonical source file + SHA-256 hash, and documents superseded same-day runs.
# Usage (project root): .\.venv\Scripts\python research\results\scripts\generate_provenance_manifest.py
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "research" / "experiments"
OUT_MD = ROOT / "research" / "results" / "PROVENANCE_2026-12-07.md"
OUT_JSON = ROOT / "research" / "results" / "PROVENANCE_2026-12-07.json"

CANONICAL_FILES = [
    ("EXP-08 ASR (run 1 summary & clips)", "research/experiments/2026-10-23_multilingual_offline_asr/run_2026-10-27/multilingual_2026-10-27_002602.csv"),
    ("EXP-08 ASR Table 09", "research/results/tables/table_09_offline_asr_exp08.md"),
    ("EXP-10 Edge CPU latency", "research/results/tables/table_11_edge_feasibility_exp10.md"),
    ("EXP-11 Clean val2017 Phase-1 baseline", "research/archive/experiments/2026-10-27_detector_baseline_val2017/baseline_val2017_2026-10-27_143755.json"),
    ("EXP-13 NYU-Edge v1 / OwnCheck v1 freeze", "research/experiments/2026-11-07_nyu_edge_dataset/nyu_edge_report_2026-11-07_235428.json"),
    ("EXP-14 Distance baselines & M5", "research/experiments/2026-11-10_distance_model/distance_eval_2026-11-10_001007.json"),
    ("EXP-14 M5 LOCO", "research/experiments/2026-11-10_distance_model/loco_2026-11-10_001007.csv"),
    ("EXP-15 9-model detector accuracy (merged)", "research/experiments/2026-11-10_detector_comparison/detectors_2026-11-12_merged.csv"),
    ("EXP-15 9-model profiling (merged)", "research/experiments/2026-11-10_detector_comparison/profile_2026-11-12_merged.csv"),
    ("EXP-15 9-model NYU/OwnCheck (merged CSV)", "research/experiments/2026-11-10_detector_comparison/detection_distance_conf0.25_2026-11-12_merged.csv"),
    ("EXP-15 8-baseline NYU/OwnCheck JSON", "research/experiments/2026-11-10_detector_comparison/detection_distance_conf0.25_2026-11-12_150642.json"),
    ("EXP-15 pico_r3 NYU/OwnCheck JSON", "research/experiments/2026-11-10_detector_comparison/detection_distance_conf0.25_2026-11-12_151556.json"),
    ("EXP-16 Grove V2 pico_r3 + yolo26n + M5", "research/experiments/2026-11-12_chip_fit/chip_fit_2026-11-12_171618.csv"),
    ("EXP-16 Grove V2 accuracy JSON", "research/experiments/2026-11-12_chip_fit/detection_distance_conf0.25_2026-11-12_171557.json"),
    ("EXP-16 M5 int8 drift", "research/experiments/2026-11-12_chip_fit/distance_int8_2026-11-12_171559.json"),
    ("EXP-19 r4a (200-ep) val2017-49", "research/experiments/2026-11-14_run4_pretrained/detectors_2026-12-07_190626.csv"),
    ("EXP-19 r4a (200-ep) profiling", "research/experiments/2026-11-14_run4_pretrained/profile_2026-12-07_190746.csv"),
    ("EXP-19 r4a NYU/OwnCheck @0.25", "research/experiments/2026-11-14_run4_pretrained/detection_distance_conf0.25_2026-12-07_190817.json"),
    ("EXP-19 r4a NYU/OwnCheck @0.10", "research/experiments/2026-11-14_run4_pretrained/detection_distance_conf0.1_2026-12-07_190839.json"),
    ("EXP-19 r4a int8 & Vela chip fit", "research/experiments/2026-11-14_run4_pretrained/chip_fit_2026-12-07_191856.csv"),
    ("EXP-19 r4a board-path NYU/OwnCheck", "research/experiments/2026-11-14_run4_pretrained/detection_distance_conf0.25_2026-12-07_191855.json"),
    ("EXP-20 pico_r3 head seed 0/1/2", "research/experiments/2026-11-14_distance_head/distance_head_eval_2026-12-07_013121.json"),
    ("EXP-20 r4a head seed 0 (incl. matched r4a)", "research/experiments/2026-11-14_distance_head/distance_head_eval_2026-12-07_190942.json"),
    ("EXP-20 r4a head seed 1", "research/experiments/2026-11-14_distance_head/distance_head_eval_2026-12-07_190954.json"),
    ("EXP-20 r4a head seed 2", "research/experiments/2026-11-14_distance_head/distance_head_eval_2026-12-07_191006.json"),
    ("EXP-20 r4a head int8 + Vela", "research/experiments/2026-11-14_distance_head/distance_int8_2026-12-07_192224.json"),
    ("EXP-20 r4a head chip-fit CSV", "research/experiments/2026-11-14_distance_head/chip_fit_2026-12-07_192224.csv"),
    ("EXP-17 12-session integration log", "research/experiments/2026-11-14_end_to_end_edge/sessions_analysis_2026-12-07_190500.json"),
    ("EXP-17 per-session breakdown", "research/experiments/2026-11-14_end_to_end_edge/sessions_analysis_2026-12-07_190500.csv"),
    ("Rigor verification (CIs, cap-matched M5, LOCO, Ridge/DirectMLP, M55, ASR)", "research/experiments/2026-12-07_rigor_verification/rigor_verification_2026-12-07_203649.json"),
]

SUPERSEDED = [
    ("2026-11-10_detector_comparison", "detectors_2026-11-10_*, *_142501/150058/1512*/1513*/1515*/1516*", "Component runs (pico_r3 + 8 baselines) consolidated into *_2026-11-12_merged.*; moved to _quarantine/ during 2026-12-10 cleanup."),
    ("2026-11-14_run4_pretrained", "detectors_2026-12-07_010631.*, detectors_2026-12-07_012319.*, chip_fit_2026-12-07_013024.*, detection_distance_*_010843/010908/012950.*", "Intermediate ep-180 pre-resume checkpoint runs; superseded by 190626-191856 (200/200 ep); moved to _quarantine/."),
    ("2026-11-14_distance_head", "distance_head_eval_2026-12-07_013509/013526/013543.*, chip_fit_2026-12-07_013620.*", "Intermediate ep-180 r4a head runs; superseded by 190942-192224 (200/200 ep); moved to _quarantine/."),
    ("2026-11-12_chip_fit", "probe_2026-11-12/", "Pre-fix export probe (in-graph decode + unsplit Concat); superseded by 170135-171618; moved to _quarantine/."),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    records = []
    for role, rel in CANONICAL_FILES:
        p = ROOT / rel
        if not p.exists():
            # Fallback glob for EXP-11/EXP-15 if filename differs slightly
            cands = sorted(p.parent.glob(p.name.split("_2026")[0] + "*")) if p.parent.is_dir() else []
            raise SystemExit(f"Missing canonical file: {rel} (candidates: {[c.name for c in cands]})")
        records.append({"role": role, "path": rel, "bytes": p.stat().st_size, "sha256": sha256(p)})

    OUT_JSON.write_text(json.dumps({"canonical": records, "superseded_same_day": SUPERSEDED}, indent=2), encoding="utf-8")

    lines = [
        "# Manuscript & Table Provenance Manifest (2026-12-07)",
        "",
        "Maps every paper-facing metric group in `research/paper/2026-12_tinyreach_v2/main.tex` and `research/results/tables/table_09..15` to its single canonical artifact and SHA-256 digest (F1).",
        "",
        "## Canonical Source Files",
        "| Metric Group / Role | Canonical Path | Bytes | SHA-256 (prefix 12) |",
        "|---|---|---:|---|",
    ]
    for r in records:
        lines.append(f"| {r['role']} | `{r['path']}` | {r['bytes']:,} | `{r['sha256'][:12]}` |")

    lines += [
        "",
        "## Superseded Same-Day / Intermediate Artifacts (Not Cited)",
        "| Experiment Folder | Superseded Pattern | Reason |",
        "|---|---|---|",
    ]
    for folder, pat, reason in SUPERSEDED:
        lines.append(f"| `{folder}` | `{pat}` | {reason} |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD} ({len(records)} canonical files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

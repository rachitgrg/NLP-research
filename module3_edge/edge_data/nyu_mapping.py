# edge_data/nyu_mapping.py
# ─────────────────────────────────────────────────────────────
# Module 3 – NYU Depth V2 class name → EDGE_CLASSES name (WORK.md M2 step 6).
#
#   • exact   : identical name → filled automatically
#   • near    : candidates for the user to approve, from two sources:
#       rule     — the NYU name's head noun is the class ("wine bottle",
#                  "bottle of soap") or a plural/singular form ("books")
#       suggested— synonyms / spellings proposed by Claude in this session
#                  (SUGGESTED below), never applied without approval
#   • blank   : everything else
# Only exact matches and user-approved near matches enter
# nyu_to_edge49.csv.  Never invent a mapping.
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_data\nyu_mapping.py candidates
#       writes NYU_EDGE_DIR/nyu_mapping_candidates.csv (with instance counts)
#   ..\.venv\Scripts\python edge_data\nyu_mapping.py write --approve "sofa=couch" "books=book" ...
#       writes NYU_EDGE_DIR/nyu_to_edge49.csv (exact + approved)
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import NYU_EDGE_DIR  # noqa: E402
from edge_training.classes import EDGE_CLASSES  # noqa: E402

# Proposed by Claude (2026-11-07) after searching nyu_class_names.csv; each needs the user's OK.
SUGGESTED: dict[str, str] = {
    "sofa": "couch",
    "television": "tv",
    "monitor": "tv",
    "refridgerator": "refrigerator",      # NYU's spelling
    "purse": "handbag",
    "plant": "potted plant",
    "ornamental plant": "potted plant",
    "table": "dining table",
    "remote control": "remote",
    "stuffed animal": "teddy bear",
    "hair dryer": "hair drier",
    "glass": "wine glass",
    "luggage": "suitcase",
}
MAPPING_COLUMNS = ["nyu_name", "edge_class", "match_type", "approved_on"]


def norm(name: str) -> str:
    return re.sub(r"[\s_\-]+", " ", name.strip().lower())


def head_noun_phrase(name: str) -> str:
    """'bottle of soap' → 'bottle'; 'wine bottle' → 'wine bottle' (head is the last word)."""
    n = norm(name)
    return n.split(" of ")[0] if " of " in n else n


def _singular_plural(a: str, b: str) -> bool:
    return a in (b + "s", b + "es") or b in (a + "s", a + "es")


def rule_candidate(nyu_name: str, edge_class: str) -> bool:
    """NYU name is a kind / plural of the class (not just mentioning it, e.g. not 'cat cage')."""
    n, e = head_noun_phrase(nyu_name), norm(edge_class)
    if norm(nyu_name) == e:
        return False                                   # exact, handled separately
    if n == e or _singular_plural(n, e):
        return True
    last_n, last_e = n.split(" ")[-1], e.split(" ")[-1]
    head_matches = last_n == last_e or _singular_plural(last_n, last_e)
    return head_matches and (n.endswith(" " + e) or _singular_plural(n, e) or len(e.split()) == 1)


def classify(nyu_names: list[str]) -> list[dict]:
    """One row per (NYU name, candidate class): match_type exact / rule / suggested."""
    edge = list(EDGE_CLASSES)
    rows = []
    for name in nyu_names:
        if name in edge:
            rows.append({"nyu_name": name, "edge_class": name, "match_type": "exact"})
            continue
        for e in edge:
            if rule_candidate(name, e):
                rows.append({"nyu_name": name, "edge_class": e, "match_type": "rule"})
        if name in SUGGESTED and not any(r["nyu_name"] == name and r["edge_class"] == SUGGESTED[name]
                                         for r in rows):
            rows.append({"nyu_name": name, "edge_class": SUGGESTED[name], "match_type": "suggested"})
    return rows


def parse_approvals(items: list[str]) -> dict[str, str]:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--approve expects NYU=EDGE, got {item!r}")
        nyu, edge = (s.strip() for s in item.split("=", 1))
        if edge not in EDGE_CLASSES:
            raise SystemExit(f"{edge!r} is not in EDGE_CLASSES")
        out[nyu] = edge
    return out


def build_mapping(nyu_names: list[str], approvals: dict[str, str], today: str) -> list[dict]:
    """Final mapping rows: exact matches + approved near matches; other NYU names blank."""
    unknown = sorted(set(approvals) - set(nyu_names))
    if unknown:
        raise SystemExit(f"approved names not in NYU: {unknown}")
    rows = []
    for name in nyu_names:
        if name in EDGE_CLASSES:
            rows.append({"nyu_name": name, "edge_class": name, "match_type": "exact", "approved_on": ""})
        elif name in approvals:
            rows.append({"nyu_name": name, "edge_class": approvals[name], "match_type": "approved_near",
                         "approved_on": today})
        else:
            rows.append({"nyu_name": name, "edge_class": "", "match_type": "", "approved_on": ""})
    return rows


def load_mapping(path: Path) -> dict[str, str]:
    """NYU name → EDGE class, only rows with a class (blank rows dropped)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        out = {r["nyu_name"]: r["edge_class"] for r in rows if r["edge_class"]}
    bad = sorted(set(out.values()) - set(EDGE_CLASSES))
    if bad:
        raise ValueError(f"mapping targets not in EDGE_CLASSES: {bad}")
    return out


def _nyu_names(out_dir: Path) -> list[str]:
    with open(out_dir / "nyu_class_names.csv", newline="", encoding="utf-8") as f:
        return [r["name"] for r in csv.DictReader(f)]


def _counts(out_dir: Path) -> tuple[Counter, Counter]:
    all_c, train_c = Counter(), Counter()
    with open(out_dir / "instances.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            all_c[r["class_name"]] += 1
            if r["split"] == "train":
                train_c[r["class_name"]] += 1
    return all_c, train_c


def main() -> None:
    parser = argparse.ArgumentParser(description="NYU → EDGE_CLASSES mapping.")
    parser.add_argument("action", choices=["candidates", "write"])
    parser.add_argument("--dir", default=str(NYU_EDGE_DIR))
    parser.add_argument("--approve", nargs="*", default=[], metavar="NYU=EDGE")
    args = parser.parse_args()
    out_dir = Path(args.dir)
    names = _nyu_names(out_dir)

    if args.action == "candidates":
        all_c, train_c = _counts(out_dir)
        rows = classify(names)
        path = out_dir / "nyu_mapping_candidates.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["nyu_name", "edge_class", "match_type", "kept_all", "kept_train"])
            w.writeheader()
            for r in sorted(rows, key=lambda r: (r["match_type"] != "exact", r["edge_class"], r["nyu_name"])):
                w.writerow({**r, "kept_all": all_c[r["nyu_name"]], "kept_train": train_c[r["nyu_name"]]})
        print(f"wrote {path}: " + ", ".join(f"{k} {v}" for k, v in Counter(r["match_type"] for r in rows).items()))
        return

    today = dt.date.today().isoformat()
    rows = build_mapping(names, parse_approvals(args.approve), today)
    path = out_dir / "nyu_to_edge49.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(f"# NYU Depth V2 class → EDGE_CLASSES; exact matches automatic, near matches approved by the "
                f"user on {today}; written by module3_edge/edge_data/nyu_mapping.py\n")
        w = csv.DictWriter(f, fieldnames=MAPPING_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    mapped = [r for r in rows if r["edge_class"]]
    print(f"wrote {path}: {len(mapped)} NYU names mapped to {len({r['edge_class'] for r in mapped})} classes")


if __name__ == "__main__":
    main()

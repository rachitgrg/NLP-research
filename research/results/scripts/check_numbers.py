# check_numbers.py
# WORK.md M10 step 6: "every number in the README and mentor summary appears in a result file".
# Extracts the numbers of one or more Markdown documents and looks each up in the result files
# (CSV / JSON / Markdown / TXT under research/experiments/ and research/results/tables/, the
# document itself excluded).  A number with d decimals matches a file value that rounds to it at
# d decimals, directly or as a percentage (× 100); an integer with >= 3 digits (commas allowed)
# must appear exactly or as a rounded file value (641 KiB ← 641.39).  Small integers (< 100: counts, IDs, dates' parts) and numbers inside
# backticks, links, IDs (EXP-15, D-31, C28, fig_15) and dates are ignored.  Prints the unmatched
# numbers with their line; exit 1 if any.  It finds unsupported numbers; it does not prove the
# matched ones are used in the right sense, so read the list it prints.
# Usage (project root): .\.venv\Scripts\python research\results\scripts\check_numbers.py <doc.md> [<doc.md> ...]
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCES = [ROOT / "research" / "experiments", ROOT / "research" / "results" / "tables"]
EXTS = {".csv", ".json", ".md", ".txt"}
NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\w])")
SKIP = [re.compile(p) for p in (r"`[^`]*`", r"\]\([^)]*\)", r"https?://\S+", r"\b(?:EXP|D|C|R|M|P|S)-?\d+\b",
                                r"\bfig_\d+\b", r"\btable_\d+\b", r"\b\d{4}-\d{2}-\d{2}\b", r"\b\d{1,2}:\d{2}\b")]


def doc_numbers(text: str) -> list[tuple[str, int, str]]:
    """(number as written, line number, line) for every checkable number."""
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        clean = line
        for p in SKIP:
            clean = p.sub(" ", clean)
        for m in NUM.finditer(clean):
            tok = m.group(1)
            if "." not in tok and int(tok.replace(",", "")) < 100:
                continue
            out.append((tok, i, line.strip()))
    return out


def file_values(paths: list[Path]) -> tuple[set[float], set[str]]:
    floats, ints = set(), set()
    for p in paths:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if p.suffix == ".md":                         # "635,341" in Markdown → 635341 (never in CSV: fields)
            text = re.sub(r"(?<!\d)(\d{1,3}(?:,\d{3})+)(?![\d.])", lambda m: m.group(1).replace(",", ""), text)
        for m in re.finditer(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", text):
            s = m.group(0)
            try:
                v = float(s)
            except ValueError:
                continue
            if math.isfinite(v):
                floats.add(v)
            if re.fullmatch(r"-?\d+", s):
                ints.add(s.lstrip("-"))
    return floats, ints


def matches(tok: str, floats: set[float], ints: set[str]) -> bool:
    if "." not in tok:
        n = tok.replace(",", "")
        return n in ints or any(round(v) == int(n) for v in floats)         # exact, or a rounded file value
    d = len(tok.split(".")[1])
    x = float(tok)
    return any(round(v, d) == x or round(v * 100, d) == x for v in floats)


def result_files(exclude: set[Path]) -> list[Path]:
    return [p for src in SOURCES if src.is_dir() for p in src.rglob("*") if p.suffix in EXTS and p.resolve() not in exclude]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check that every number in a document appears in a result file.")
    ap.add_argument("docs", nargs="+", type=Path)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    floats, ints = file_values(result_files({d.resolve() for d in args.docs}))
    bad = 0
    for doc in args.docs:
        nums = doc_numbers(doc.read_text(encoding="utf-8"))
        miss = [(t, i, l) for t, i, l in nums if not matches(t, floats, ints)]
        print(f"{doc}: {len(nums)} numbers checked, {len(miss)} not found in result files")
        for t, i, l in miss:
            print(f"  line {i}: {t}   | {l[:110]}")
        bad += len(miss)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

# check_numbers.py
# WORK.md M10 step 6 + M5 arithmetic audit:
#   "every number in the README, mentor summary, or manuscript appears in a result file".
# Extracts checkable numbers from Markdown (.md) or LaTeX (.tex) documents and looks each up
# in the result files (CSV / JSON / Markdown / TXT under research/experiments/ and
# research/results/tables/, the document itself excluded).  A number with d decimals matches a
# file value that rounds to it at d decimals, directly or as a percentage (× 100); an integer
# with >= 3 digits (commas allowed) must appear exactly or as a rounded file value (641 KiB ← 641.39).
# Small integers (< 100) and non-metric tokens (IDs, dates, LaTeX formatting args) are ignored.
# Also flags explicit integer fractions k/n whose computed ratio does not match a paired decimal/percentage.
# Usage (project root): .\.venv\Scripts\python research\results\scripts\check_numbers.py <doc> [<doc> ...]
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCES = [ROOT / "research" / "experiments", ROOT / "research" / "results" / "tables"]
EXTS = {".csv", ".json", ".md", ".txt"}
NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w])")
SKIP = [re.compile(p) for p in (r"`[^`]*`", r"\]\([^)]*\)", r"https?://\S+", r"\b(?:EXP|D|C|R|M|P|S)-?\d+\b",
                                r"\bfig_\d+\b", r"\btable_\d+\b", r"\b\d{4}-\d{2}-\d{2}\b", r"\b\d{1,2}:\d{2}\b")]

# LaTeX commands whose arguments are formatting/labels/citations rather than reported metrics
TEX_DROP_CMDS = [
    re.compile(r"(?<!\\)%.*$"),
    re.compile(r"\\(?:documentclass|usepackage|bibliographystyle|bibliography|graphicspath|cite|ref|label|url|href)\b(?:\[[^\]]*\])?\{[^}]*\}"),
    re.compile(r"\\(?:fontsize|setlength|vspace|hspace|includegraphics|resizebox|parbox)\b(?:\[[^\]]*\])?(?:\{[^}]*\}){1,2}"),
    re.compile(r"\\begin\{(?:minipage|tabular|table|figure)\*?\}(?:\[[^\]]*\])?(?:\{[^}]*\})?"),
    re.compile(r"\\end\{[^}]+\}"),
    re.compile(r"\\(?:r4a|r4b|pico_r3|yolo26n|yolov8n|yoloe|faster-whisper|spaCy|M5|B0|B1|B2)\b"),
    re.compile(r"\b(?:r4a|r4b|pico_r3|pico_a|yolo26n_\d+|yolov8n_\d+|ssdlite\d+|frcnn_\w+|feat_p\d+|box_p\d+|2026-\d{2}-\d{2}_\w+)\b"),
]


def _clean_tex(text: str) -> str:
    """Strip LaTeX boilerplate while keeping numeric metric text intact."""
    out_lines = []
    in_body = False
    for line in text.splitlines():
        if r"\begin{document}" in line:
            in_body = True
            continue
        if not in_body and r"\documentclass" in text:
            continue
        if r"\begin{author}" in line or r"\author{" in line:
            continue
        s = line
        for pat in TEX_DROP_CMDS:
            s = pat.sub(" ", s)
        s = s.replace(r"\,", " ").replace(r"\%", "%").replace("~", " ").replace("--", " ")
        # Remove backslashed command names (keeping braced metric content)
        s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
        s = s.replace("{", " ").replace("}", " ").replace("$", " ")
        out_lines.append(s)
    return "\n".join(out_lines)


def doc_numbers(text: str, is_tex: bool = False) -> list[tuple[str, int, str]]:
    """(number as written, line number, line) for every checkable number."""
    src = _clean_tex(text) if is_tex else text
    out = []
    for i, line in enumerate(src.splitlines(), 1):
        clean = line
        for p in SKIP:
            clean = p.sub(" ", clean)
        for m in NUM.finditer(clean):
            tok = m.group(1)
            if "." not in tok and int(tok.replace(",", "")) < 100:
                continue
            out.append((tok, i, line.strip()))
    return out


def ratio_warnings(text: str, is_tex: bool = False) -> list[tuple[int, str, float, str]]:
    """Flag clauses where an explicit integer fraction k/n appears next to a decimal/pct that disagrees with k/n."""
    src = _clean_tex(text) if is_tex else text
    warns = []
    frac_re = re.compile(r"(?<![/\d.])(\d{1,3}(?:,\d{3})+|\d+)\s*/\s*(\d{1,3}(?:,\d{3})+|\d+)(?![/\d.])")
    for i, line in enumerate(src.splitlines(), 1):
        for m in frac_re.finditer(line):
            k = int(m.group(1).replace(",", ""))
            n = int(m.group(2).replace(",", ""))
            if n < 20 or k > n:
                continue
            ratio = k / n
            # Check immediate clause (up to 40 chars before fraction, stopping at , ; ] vs. or "and")
            window = re.split(r"[,;\]]|\bvs\.|\band\b", line[max(0, m.start() - 40):m.start()])[-1]
            decs = re.findall(r"(\d+\.\d+)\s*(%)?", window)
            if decs:
                val_s, pct = decs[-1]
                val = float(val_s) / (100.0 if pct else 1.0)
                if 0.0 <= val <= 1.0 and abs(val - ratio) > 0.02:
                    warns.append((i, f"{m.group(1)}/{m.group(2)}", ratio, f"preceded by {val_s}{pct} in: {line.strip()[:100]}"))
    return warns


def file_records(paths: list[Path]) -> list[tuple[Path, str, set[float], set[str]]]:
    """Line/section-scoped numeric records for row-keyed table provenance checks."""
    records: list[tuple[Path, str, set[float], set[str]]] = []
    for p in paths:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for raw_line in text.splitlines():
            line = raw_line
            if p.suffix == ".md":
                line = re.sub(r"(?<!\d)(\d{1,3}(?:,\d{3})+)(?![\d])", lambda m: m.group(1).replace(",", ""), line)
            fs, ins = set(), set()
            for m in re.finditer(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", line):
                s = m.group(0)
                try:
                    v = float(s)
                    if math.isfinite(v):
                        fs.add(v)
                except ValueError:
                    pass
                if re.fullmatch(r"-?\d+", s):
                    ins.add(s.lstrip("-"))
            if fs or ins:
                records.append((p, raw_line.lower(), fs, ins))
    return records


def table_row_warnings(text: str, records: list[tuple[Path, str, set[float], set[str]]]) -> list[str]:
    """Check LaTeX table rows and manuscript hygiene (placeholders, stale docs, key-scoped provenance)."""
    warns: list[str] = []
    for i, line in enumerate(text.splitlines(), 1):
        if re.search(r"\\emph\{\[[^\]]+\]\}|CLAUDE\.md", line):
            warns.append(f"line {i}: unresolved template placeholder or stale repo ref: {line.strip()[:90]}")
        if "&" not in line or line.lstrip().startswith("%") or r"\textbf{" in line:
            continue
        cells = [re.sub(r"\\[a-zA-Z]+\*?|\{|\}|\\,", " ", c).strip() for c in line.split("&")]
        keys = [k.lower() for k in re.findall(r"[a-zA-Z][a-zA-Z0-9_\-]{2,}", " ".join(cells[:2]))
                if k.lower() not in {"all", "nyu", "outline", "prior", "area", "det", "placed", "frames", "dense", "depth", "int", "geom"}]
        if not keys:
            continue
        row_nums = []
        for m in NUM.finditer(" ".join(cells[2:])):
            tok = m.group(1)
            if "." in tok or int(tok.replace(",", "")) >= 100:
                row_nums.append(tok)
        if not row_nums:
            continue
        matched_recs = [r for r in records if any(k.replace("_", "") in r[1].replace("_", "") or k in r[1] for k in keys)]
        if matched_recs:
            rec_fs = set().union(*(r[2] for r in matched_recs))
            rec_is = set().union(*(r[3] for r in matched_recs))
            unmatched = [t for t in row_nums if not matches(t, rec_fs, rec_is)]
            if len(unmatched) == len(row_nums):
                warns.append(f"line {i}: no number matched same-key records for keys={keys[:3]} ({unmatched[:3]})")
    return warns


def file_values(paths: list[Path]) -> tuple[set[float], set[str]]:
    floats, ints = set(), set()
    for p in paths:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if p.suffix == ".md":                         # "635,341" or "1,121.84" in Markdown → unformatted (never in CSV)
            text = re.sub(r"(?<!\d)(\d{1,3}(?:,\d{3})+)(?![\d])", lambda m: m.group(1).replace(",", ""), text)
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
    clean = tok.replace(",", "")
    d = len(clean.split(".")[1])
    x = float(clean)
    return any(round(v, d) == x or round(v * 100, d) == x for v in floats)


def result_files(exclude: set[Path]) -> list[Path]:
    return [p for src in SOURCES if src.is_dir() for p in src.rglob("*") if p.suffix in EXTS and p.resolve() not in exclude]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check that every number in a document appears in a result file.")
    ap.add_argument("docs", nargs="+", type=Path)
    ap.add_argument("--check-ratios", action="store_true", help="Also flag k/n fractions that disagree with a preceding rate.")
    ap.add_argument("--check-tables", action="store_true", help="Check table-keyed provenance & LaTeX template hygiene.")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rfiles = result_files({d.resolve() for d in args.docs})
    floats, ints = file_values(rfiles)
    records = file_records(rfiles) if args.check_tables else []
    bad = 0
    for doc in args.docs:
        raw = doc.read_text(encoding="utf-8")
        is_tex = doc.suffix.lower() == ".tex"
        nums = doc_numbers(raw, is_tex=is_tex)
        miss = [(t, i, l) for t, i, l in nums if not matches(t, floats, ints)]
        print(f"{doc}: {len(nums)} numbers checked, {len(miss)} not found in result files")
        for t, i, l in miss:
            print(f"  line {i}: {t}   | {l[:110]}")
        bad += len(miss)
        if args.check_ratios:
            rw = ratio_warnings(raw, is_tex=is_tex)
            if rw:
                print(f"{doc}: {len(rw)} ratio warning(s)")
                for i, frac, ratio, msg in rw:
                    print(f"  line {i}: {frac} = {ratio:.3f} ({msg})")
                bad += len(rw)
        if args.check_tables and is_tex:
            tw = table_row_warnings(raw, records)
            if tw:
                print(f"{doc}: {len(tw)} table/hygiene warning(s)")
                for msg in tw:
                    print(f"  {msg}")
                bad += len(tw)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

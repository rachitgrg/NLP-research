# generate_offline_tables.py
# Paper tables 09-11 for the offline system (2026-10-27):
#   table_09  EXP-08 offline speech recognition, Hindi + English, vs Sarvam
#   table_10  EXP-09 offline end-to-end sessions (archived Phase-1 table)
#   table_11  EXP-10 speed without a GPU (Whisper and detectors)
# Inputs are the frozen copies in research/experiments/ (and
# research/archive/experiments/ for EXP-09), never the live module folders.
# Writes only tables 09-11 (tables 01-08 and generate_tables.py were removed in D-23; tag v1-offline-laptop).
# Usage (project root): .\.venv\Scripts\python research\results\scripts\generate_offline_tables.py [--out <folder>]
import os
import csv
import glob
import math
import argparse
import statistics

# Project root: this file is research/results/scripts/<name>.py
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
research_dir = os.path.join(base_dir, 'research')
exp_dir = os.path.join(research_dir, 'experiments')
_parser = argparse.ArgumentParser()
_parser.add_argument('--out', help='write into this folder instead of research/results/ (verification runs)')
_args = _parser.parse_args()
tables_dir = os.path.join(_args.out or os.path.join(research_dir, 'results'), 'tables')
os.makedirs(tables_dir, exist_ok=True)

EXP08_RUN = os.path.join(exp_dir, '2026-10-23_multilingual_offline_asr', 'run_2026-10-27')
EXP09_DIR = os.path.join(research_dir, 'archive', 'experiments', '2026-10-27_offline_end_to_end')
EXP10_DIR = os.path.join(exp_dir, '2026-10-23_edge_feasibility')
ARCHIVE_TABLES_DIR = os.path.join(research_dir, 'archive', 'results', 'tables')


def read_csv(path):
    with open(path, 'r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write_md_table(filename, headers, rows, notes=(), out_dir=None):
    target_dir = out_dir or tables_dir
    os.makedirs(target_dir, exist_ok=True)
    path = os.path.join(target_dir, filename)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('| ' + ' | '.join(headers) + ' |\n')
        f.write('|' + '|'.join(['---' for _ in headers]) + '|\n')
        for row in rows:
            f.write('| ' + ' | '.join([str(x) for x in row]) + ' |\n')
        if notes:
            f.write('\n')
            for note in notes:
                f.write(f'{note}\n')


def load_clip_runs(folder):
    """Per-clip rows of every backend in a run folder: {backend: {audio_file: row}}."""
    runs = {}
    for path in sorted(glob.glob(os.path.join(folder, 'multilingual_*.csv'))):
        if path.endswith('_summary.csv'):
            continue
        rows = read_csv(path)
        runs[rows[0]['backend']] = {r['audio_file']: r for r in rows}
    return runs


def accuracy(rows):
    return sum(r['correct'] == 'True' for r in rows) / len(rows)


def exact_mcnemar(b, c):
    """Two-sided exact McNemar p-value (binomial test on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def pct(x):
    return f'{x * 100:.1f}'


# TABLE 9: EXP-08 offline speech recognition
gpu_runs = load_clip_runs(EXP08_RUN)
sarvam = gpu_runs['sarvam']
order = ['whisper:tiny', 'whisper:tiny+hint', 'whisper:base', 'whisper:base+hint',
         'whisper:small', 'whisper:small+hint', 'whisper:medium', 'whisper:medium+hint',
         'whisper:large-v3', 'whisper:large-v3+hint', 'sarvam']
t9_rows = []
for backend in order:
    clips = gpu_runs[backend]
    rows = list(clips.values())
    en = [r for r in rows if r['language'] == 'en']
    hi = [r for r in rows if r['language'] == 'hi']
    hi_as_hi = sum(r['detected_language'] == 'hi' for r in hi)
    hi_as_ur = sum(r['detected_language'] == 'ur' for r in hi)
    lats = [float(r['latency_s']) for r in rows]
    if backend == 'sarvam':
        paired = '—'
    else:
        b = sum(sarvam[k]['correct'] == 'True' and r['correct'] != 'True' for k, r in clips.items())
        c = sum(sarvam[k]['correct'] != 'True' and r['correct'] == 'True' for k, r in clips.items())
        p = exact_mcnemar(b, c)
        paired = f'{b} / {c} (p {"< 0.001" if p < 0.001 else f"= {p:.3f}"})'
    hint = backend.endswith('+hint') or backend == 'sarvam'
    t9_rows.append([
        backend.replace('whisper:', 'Whisper ').replace('sarvam', 'Sarvam Saaras v3 (cloud)'),
        pct(accuracy(en)), pct(accuracy(hi)), pct(accuracy(rows)),
        'given' if hint else f'{hi_as_hi}/60 hi, {hi_as_ur}/60 ur',
        f'{statistics.median(lats):.2f}', f'{max(lats):.2f}', paired,
    ])
write_md_table('table_09_offline_asr_exp08.md',
    ['Recogniser', 'Object acc. EN (%)', 'Object acc. HI (%)', 'Object acc. all (%)',
     'Hindi clips: detected language', 'Median latency (s)', 'Max latency (s)',
     'vs Sarvam: Sarvam-only / Whisper-only correct (exact McNemar)'],
    t9_rows,
    notes=[
        'EXP-08 run 1 (2026-10-27): 120 clips = 3 speakers × 20 prompts × {English, Hindi}, quiet room, laptop microphone, one take each.',
        'Whisper: faster-whisper, task translate, on-device, RTX 3050 6 GB (int8_float16), `OFFLINE_MODE=true`. "+hint" = language given; without it Whisper detects the language per clip.',
        'Object accuracy: the parsed object after `normalize_target` equals the gold object. n = 60 per language (≈ ±8 pp 95 % interval at 90 %).',
        'Sarvam: cloud API (network), translate mode; its latency includes the network.',
        'McNemar p-values are uncorrected for multiple comparisons; for the Bonferroni-corrected reading see `claims_and_limitations.md` C21.',
        'Source: `research/experiments/2026-10-23_multilingual_offline_asr/run_2026-10-27/multilingual_*.csv`; script `research/results/scripts/generate_offline_tables.py`.',
    ])


# TABLE 10: EXP-09 offline end-to-end sessions, final configuration
run1 = read_csv(os.path.join(EXP09_DIR, 'session_latency_2026-10-27.csv'))
rerun = read_csv(os.path.join(EXP09_DIR, 'session_latency_2026-10-27_022725.csv'))
# Final configuration: closed-set sessions from run 1 (unaffected by the D-20 fix)
# plus the open-vocabulary re-runs after the fix. Unnamed rows are not scripted sessions.
final = [r for r in run1 if r['detection_mode'] == 'closed-set'] + [r for r in rerun if r['scenario']]
t10_rows = []
for r in sorted(final, key=lambda r: (r['spoken_language'], r['scenario'])):
    asr = f"{float(r['asr_s']):.2f}" + ('†' if 'asr_load_s' not in r else '')
    t10_rows.append([
        r['scenario'].replace('_fix', ''), r['spoken_language'], r['reply_language'], r['target'],
        r['detection_mode'], asr, f"{float(r['first_sighting_s']):.2f}",
        f"{float(r['arrival_s']):.1f}" if r['arrival_s'] else '—', r['finish_reason'],
    ])
arrivals = [float(r['arrival_s']) for r in final if r['arrival_s']]
asr_clean = [float(r['asr_s']) for r in final if 'asr_load_s' in r]
t10_rows.append([
    f'**{sum(r["finish_reason"] == "arrived" for r in final)}/{len(final)} arrived**', '', '', '', '',
    f'median {statistics.median(asr_clean):.2f} (n = {len(asr_clean)})', '',
    f'median {statistics.median(arrivals):.1f}', '',
])
write_md_table('table_10_offline_sessions_exp09.md',
    ['Scenario', 'Spoken', 'Reply', 'Target', 'Detector', 'Recognition (s)',
     'First sighting (s)', 'Time to arrival (s)', 'Finish'],
    t10_rows,
    notes=[
        'EXP-09 (2026-10-27): `assistant.py --scenario <id>`, Airplane mode and Wi-Fi off, `OFFLINE_MODE=true`, Whisper large-v3 on CUDA with the language given, laptop webcam, one desk, one tester, `--no-obstacles`.',
        'Final configuration = the 6 closed-set sessions of run 1 + the 4 open-vocabulary sessions re-run after the D-20 arrival fix (commit `5b1c847`). The 4 run-1 open-vocabulary sessions that had to be stopped are reported in the EXP-09 README, not here.',
        '† Run 1 logged recognition including the ~8 s Whisper model load after the user spoke (bug 2, fixed before the re-run); those values are not recognition latency. The median uses the re-run rows only.',
        'First sighting and arrival are measured from the start of the search. Arrival is the box-area heuristic (D-07, D-20), not a measured distance.',
        'Source: `research/archive/experiments/2026-10-27_offline_end_to_end/session_latency_2026-10-27*.csv`; script `research/results/scripts/generate_offline_tables.py`.',
    ],
    out_dir=tables_dir if _args.out else ARCHIVE_TABLES_DIR)


# TABLE 11: EXP-10 speed without a GPU
cpu_runs = load_clip_runs(os.path.join(EXP10_DIR, 'whisper_cpu_2026-10-27'))
t11_rows = []
for backend in ['whisper:small+hint', 'whisper:medium+hint', 'whisper:large-v3+hint']:
    for device, runs in (('RTX 3050 GPU', gpu_runs), ('Ryzen 5 7640HS CPU', cpu_runs)):
        rows = list(runs[backend].values())
        en = [r for r in rows if r['language'] == 'en']
        hi = [r for r in rows if r['language'] == 'hi']
        t11_rows.append([
            backend.replace('whisper:', 'Whisper '), device,
            f"{statistics.median(float(r['latency_s']) for r in rows):.2f} s / request",
            f'EN {pct(accuracy(en))} %, HI {pct(accuracy(hi))} %',
        ])
detectors = read_csv(os.path.join(EXP10_DIR, 'detectors_cpu_vs_gpu_2026-10-23.csv'))
names = {'best.pt': 'YOLOv8n 15-class (closed set)', 'yoloe-26s-seg.pt': 'YOLOE-26s text prompt (open vocab.)'}
for model in ['best.pt', 'yoloe-26s-seg.pt']:
    for device, imgsz in (('cuda', '640'), ('cpu', '640'), ('cpu', '320')):
        rows = [r for r in detectors if r['model'] == model and r['device'] == device and r['imgsz'] == imgsz]
        ms = '–'.join(sorted({f"{float(r['median_ms']):.1f}" for r in rows}, key=float))
        t11_rows.append([
            f'{names[model]}, {imgsz} px', 'RTX 3050 GPU' if device == 'cuda' else 'Ryzen 5 7640HS CPU',
            f'{ms} ms / frame', 'not measured (speed only)',
        ])
write_md_table('table_11_edge_feasibility_exp10.md',
    ['Model', 'Device', 'Median time (model only)', 'Accuracy on the same inputs'],
    t11_rows,
    notes=[
        'EXP-10. Whisper: the 120 EXP-08 clips, language given; GPU int8_float16 (2026-10-27 EXP-08 run), CPU int8 (2026-10-27). Compute type differs, which shifts English accuracy by up to 3 clips.',
        'Detectors (2026-10-23): one COCO image, model-only time (no camera capture or drawing), median of 100 runs on the GPU (two runs, range shown) and 30 runs on the CPU. 320 px accuracy was not measured.',
        'Sources: `research/experiments/2026-10-23_edge_feasibility/whisper_cpu_2026-10-27/`, `detectors_cpu_vs_gpu_2026-10-23.csv`, and the EXP-08 GPU run; script `research/results/scripts/generate_offline_tables.py`.',
    ])

print('Tables 09-11 generated successfully.')

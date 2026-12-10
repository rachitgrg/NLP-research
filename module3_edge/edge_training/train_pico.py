# edge_training/train_pico.py
# ─────────────────────────────────────────────────────────────
# Module 3 – train pico-A (pico_a.yaml, 49 classes) from scratch, or
# from earlier pico-A weights (--init-weights, EXP-12 run 2)
# (WORK.md M1 6d–e, EXP-12).  Ask the user before every run.
#
# 1. Writes pico_data.yaml (make_data_yaml.py) and checks the data exist.
# 2. Builds the model and prints params and GFLOPs at --imgsz.  Stops if
#    they are outside the expected range (≈0.41–0.42 M params; ≈0.20
#    GFLOPs at 224, Ultralytics/THOP convention: 2 × MACs).
# 3. Saves <project>/<name>_meta.json (git commit, package versions,
#    arguments, model size, latest build report) and trains.
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_training\train_pico.py --epochs 1 --name timing   # timing test
#   ..\.venv\Scripts\python edge_training\train_pico.py --epochs <N>                # full run
#   ..\.venv\Scripts\python edge_training\train_pico.py --resume <name>             # continue an interrupted run
#   ..\.venv\Scripts\python edge_training\train_pico.py --epochs <N> --init-weights <best.pt> --patience 30 --name <new>
#       new run that starts from earlier pico-A weights (passed to Ultralytics
#       as pretrained=<path>; fresh optimizer and LR schedule, not a resume)
#   Run 3 (one long run from scratch, user decision 2026-11-09):
#   ..\.venv\Scripts\python edge_training\train_pico.py --config pico_a_r3 --train-set coco2017train
#       --imgsz 320 --epochs 200 --patience 50
#       --config: pico_a (runs 1-2, pico_a.yaml) or pico_a_r3 (candidate B,
#       pico_a_r3.yaml); --train-set: coco2014 (runs 1-2) or coco2017train
#       (build_coco_run3.py).  Each config has its own expected size range.
# Output: edge_training/runs/<name>/ (gitignored; Ultralytics weights,
# results.csv, args.yaml).  Never overwrites: refuses an existing name.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import DATA_DIR, MODULE2_ROOT, MODULE_ROOT  # noqa: E402  (sets the offline flags first)
from edge_training.classes import EDGE_CLASSES  # noqa: E402
from edge_training.make_data_yaml import (  # noqa: E402
    DATA_YAML, DATA_YAML_RUN3, TRAIN_REL, TRAIN_REL_RUN3, VAL_REL, write_data_yaml,
)

MODEL_CFG = MODULE_ROOT / "edge_training" / "pico_a.yaml"
RUNS_DIR = MODULE_ROOT / "edge_training" / "runs"
PARAMS_RANGE = (400_000, 430_000)          # plan: about 0.41–0.42 M
GFLOPS_224_RANGE = (0.18, 0.22)            # plan: about 0.20 GFLOPs at 224

# config → (model yaml, training params range, GFLOPs-at-224 range)
CONFIGS: dict[str, tuple[Path, tuple[int, int], tuple[float, float]]] = {
    "pico_a": (MODEL_CFG, PARAMS_RANGE, GFLOPS_224_RANGE),
    # candidate B: 709,492 params (635,341 deployed), 0.2266 GFLOPs at 224 (2026-11-09)
    "pico_a_r3": (MODULE_ROOT / "edge_training" / "pico_a_r3.yaml", (700_000, 720_000), (0.21, 0.24)),
}
# train set → (train folder relative to DATA_DIR, data yaml, build report pattern)
TRAIN_SETS: dict[str, tuple[str, Path, str]] = {
    "coco2014": (TRAIN_REL, DATA_YAML, "build_report_20*.json"),
    "coco2017train": (TRAIN_REL_RUN3, DATA_YAML_RUN3, "build_report_run3_*.json"),
}


def model_size(imgsz: int, config: str = "pico_a") -> dict:
    """Params and GFLOPs (Ultralytics/THOP, 2 × MACs) of a pico-A config at imgsz."""
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import get_flops, get_num_params

    model = DetectionModel(str(CONFIGS[config][0]), nc=len(EDGE_CLASSES), verbose=False)
    return {"params": get_num_params(model), "gflops": round(get_flops(model, imgsz), 4),
            "gflops_224": round(get_flops(model, 224), 4), "imgsz": imgsz}


def check_size(size: dict, config: str = "pico_a") -> None:
    _, (lo, hi), gflops_range = CONFIGS[config]
    if not lo <= size["params"] <= hi:
        raise SystemExit(f"{config} has {size['params']:,} params, expected {lo:,}–{hi:,}. Stop and report.")
    lo, hi = gflops_range
    if not lo <= size["gflops_224"] <= hi:
        raise SystemExit(f"{config} has {size['gflops_224']} GFLOPs at 224, expected {lo}–{hi}. Stop and report.")


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=MODULE_ROOT).stdout.strip()
    except OSError:
        return ""


def _versions() -> dict:
    import torch
    import ultralytics

    return {"python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""}


def latest_build_report(pattern: str = "build_report_20*.json") -> str:
    reports = sorted((MODULE_ROOT / "edge_training").glob(pattern))
    return reports[-1].name if reports else ""


def use_local_amp_weights() -> None:
    """Ultralytics' AMP self-check loads yolo26n.pt from its global weights
    folder and would try to download it offline; point it at our copy."""
    import ultralytics.utils as ul_utils

    if (MODULE2_ROOT / "weights" / "yolo26n.pt").is_file():
        ul_utils.WEIGHTS_DIR = MODULE2_ROOT / "weights"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_init_weights(path: Path, config: str = "pico_a") -> dict:
    """Refuse initial weights that are not a pico-A checkpoint for EDGE_CLASSES.

    Ultralytics transfers weights by matching layer names and shapes and
    silently skips the rest, so a wrong file would start mostly untrained."""
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.torch_utils import get_num_params

    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"--init-weights: {path} not found")
    model, ckpt = load_checkpoint(path)
    names = model.names if isinstance(model.names, list) else [model.names[i] for i in sorted(model.names)]
    if names != list(EDGE_CLASSES):
        raise SystemExit(f"--init-weights: {path} has {len(names)} classes that differ from EDGE_CLASSES")
    params = get_num_params(model)
    expected = model_size(224, config)["params"]
    if params != expected:
        raise SystemExit(f"--init-weights: {path} has {params:,} params, {config} has {expected:,}")
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size, "params": params,
            "checkpoint_epoch": ckpt.get("epoch"), "checkpoint_date": ckpt.get("date")}


def train_kwargs(args: argparse.Namespace, data_yaml: Path) -> dict:
    """Arguments for YOLO(pico_a.yaml).train(); pretrained = initial weights path or False (from scratch)."""
    return {"data": str(data_yaml), "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch,
            "workers": args.workers, "seed": args.seed, "project": args.project, "name": args.name,
            "pretrained": str(Path(args.init_weights).resolve()) if args.init_weights else False,
            "patience": args.patience, "exist_ok": False, "device": args.device}


def resume_run(project: Path, name: str) -> None:
    """Continue an interrupted run (same settings, from its last saved epoch); logged in its meta file."""
    last = project / name / "weights" / "last.pt"
    if not last.is_file():
        raise SystemExit(f"nothing to resume: {last} not found")
    meta_path = project / f"{name}_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.setdefault("resumed", []).append({"at": dt.datetime.now().isoformat(timespec="seconds"),
                                               "git_commit": _git_commit()})
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    use_local_amp_weights()
    from ultralytics import YOLO

    print(f"resuming {last}")
    YOLO(str(last)).train(resume=True)


def main() -> None:
    today = dt.date.today().isoformat()
    parser = argparse.ArgumentParser(description="Train pico-A (49 classes) from scratch or from earlier pico-A weights.")
    parser.add_argument("--epochs", type=int, help="required for a new run")
    parser.add_argument("--resume", metavar="NAME", help="continue an interrupted run from runs/NAME/weights/last.pt")
    parser.add_argument("--config", choices=sorted(CONFIGS), default="pico_a", help="model config (run 3: pico_a_r3)")
    parser.add_argument("--train-set", choices=sorted(TRAIN_SETS), default="coco2014",
                        help="training images (run 3: coco2017train)")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", default=str(RUNS_DIR))
    parser.add_argument("--name", default=None, help="run name (default <config>_49c_<imgsz>_<date>)")
    parser.add_argument("--device", default=None, help="0 / cpu (default: Ultralytics auto)")
    parser.add_argument("--init-weights", metavar="PT", default=None,
                        help="start from these pico-A weights (e.g. an earlier run's best.pt) instead of from scratch")
    parser.add_argument("--patience", type=int, default=100,
                        help="early stop after N epochs without val mAP50-95 improvement (Ultralytics default 100)")
    args = parser.parse_args()

    if args.resume:
        resume_run(Path(args.project), args.resume)
        return
    if args.epochs is None:
        parser.error("--epochs is required for a new run")

    if args.name is None:
        args.name = f"{args.config}_49c_{args.imgsz}_{today}"
    run_dir = Path(args.project) / args.name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists; choose another --name (runs are never overwritten).")

    train_rel, yaml_path, report_pattern = TRAIN_SETS[args.train_set]
    data_yaml = write_data_yaml(yaml_path, train_rel=train_rel)
    for rel in (train_rel, VAL_REL):
        if not (DATA_DIR / rel).is_dir():
            raise SystemExit(f"missing {DATA_DIR / rel}: run edge_training/build_coco_subset.py "
                             f"(or build_coco_run3.py for coco2017train) first")

    size = model_size(args.imgsz, args.config)
    print(f"{args.config}: {size['params']:,} params, {size['gflops']} GFLOPs at {args.imgsz} "
          f"({size['gflops_224']} at 224; Ultralytics/THOP, 2 × MACs)")
    check_size(size, args.config)
    init = check_init_weights(Path(args.init_weights), args.config) if args.init_weights else None
    if init:
        print(f"initial weights: {init['path']} (epoch {init['checkpoint_epoch']}, sha256 {init['sha256'][:12]}...)")

    use_local_amp_weights()
    Path(args.project).mkdir(parents=True, exist_ok=True)
    meta = {
        "script": "module3_edge/edge_training/train_pico.py",
        "arguments": vars(args),
        "model_cfg": f"module3_edge/edge_training/{CONFIGS[args.config][0].name}",
        "data_yaml": data_yaml.name,
        "train_set": f"{args.train_set} ({train_rel})",
        "dataset_build_report": latest_build_report(report_pattern),
        "model_size": size,
        "init_weights": init,
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "versions": _versions(),
    }
    meta_path = Path(args.project) / f"{args.name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"meta: {meta_path}")

    from ultralytics import YOLO

    model = YOLO(str(CONFIGS[args.config][0]))
    model.train(**train_kwargs(args, data_yaml))


if __name__ == "__main__":
    main()

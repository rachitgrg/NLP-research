# edge_training/train_pico.py
# ─────────────────────────────────────────────────────────────
# Module 3 – train pico-A (pico_a.yaml, 49 classes) from scratch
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
# Output: edge_training/runs/<name>/ (gitignored; Ultralytics weights,
# results.csv, args.yaml).  Never overwrites: refuses an existing name.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import DATA_DIR, MODULE2_ROOT, MODULE_ROOT  # noqa: E402  (sets the offline flags first)
from edge_training.classes import EDGE_CLASSES  # noqa: E402
from edge_training.make_data_yaml import TRAIN_REL, VAL_REL, write_data_yaml  # noqa: E402

MODEL_CFG = MODULE_ROOT / "edge_training" / "pico_a.yaml"
RUNS_DIR = MODULE_ROOT / "edge_training" / "runs"
PARAMS_RANGE = (400_000, 430_000)          # plan: about 0.41–0.42 M
GFLOPS_224_RANGE = (0.18, 0.22)            # plan: about 0.20 GFLOPs at 224


def model_size(imgsz: int) -> dict:
    """Params and GFLOPs (Ultralytics/THOP, 2 × MACs) of pico-A at imgsz."""
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import get_flops, get_num_params

    model = DetectionModel(str(MODEL_CFG), nc=len(EDGE_CLASSES), verbose=False)
    return {"params": get_num_params(model), "gflops": round(get_flops(model, imgsz), 4),
            "gflops_224": round(get_flops(model, 224), 4), "imgsz": imgsz}


def check_size(size: dict) -> None:
    lo, hi = PARAMS_RANGE
    if not lo <= size["params"] <= hi:
        raise SystemExit(f"pico-A has {size['params']:,} params, expected {lo:,}–{hi:,}. Stop and report.")
    lo, hi = GFLOPS_224_RANGE
    if not lo <= size["gflops_224"] <= hi:
        raise SystemExit(f"pico-A has {size['gflops_224']} GFLOPs at 224, expected {lo}–{hi}. Stop and report.")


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


def latest_build_report() -> str:
    reports = sorted((MODULE_ROOT / "edge_training").glob("build_report_*.json"))
    return reports[-1].name if reports else ""


def use_local_amp_weights() -> None:
    """Ultralytics' AMP self-check loads yolo26n.pt from its global weights
    folder and would try to download it offline; point it at our copy."""
    import ultralytics.utils as ul_utils

    if (MODULE2_ROOT / "weights" / "yolo26n.pt").is_file():
        ul_utils.WEIGHTS_DIR = MODULE2_ROOT / "weights"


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
    parser = argparse.ArgumentParser(description="Train pico-A (49 classes) from scratch.")
    parser.add_argument("--epochs", type=int, help="required for a new run")
    parser.add_argument("--resume", metavar="NAME", help="continue an interrupted run from runs/NAME/weights/last.pt")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", default=str(RUNS_DIR))
    parser.add_argument("--name", default=f"pico_a_49c_224_{today}")
    parser.add_argument("--device", default=None, help="0 / cpu (default: Ultralytics auto)")
    args = parser.parse_args()

    if args.resume:
        resume_run(Path(args.project), args.resume)
        return
    if args.epochs is None:
        parser.error("--epochs is required for a new run")

    run_dir = Path(args.project) / args.name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists; choose another --name (runs are never overwritten).")

    data_yaml = write_data_yaml()
    for rel in (TRAIN_REL, VAL_REL):
        if not (DATA_DIR / rel).is_dir():
            raise SystemExit(f"missing {DATA_DIR / rel}: run edge_training/build_coco_subset.py first")

    size = model_size(args.imgsz)
    print(f"pico-A: {size['params']:,} params, {size['gflops']} GFLOPs at {args.imgsz} "
          f"({size['gflops_224']} at 224; Ultralytics/THOP, 2 × MACs)")
    check_size(size)

    use_local_amp_weights()
    Path(args.project).mkdir(parents=True, exist_ok=True)
    meta = {
        "script": "module3_edge/edge_training/train_pico.py",
        "arguments": vars(args),
        "model_cfg": "module3_edge/edge_training/pico_a.yaml",
        "data_yaml": data_yaml.name,
        "dataset_build_report": latest_build_report(),
        "model_size": size,
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "versions": _versions(),
    }
    meta_path = Path(args.project) / f"{args.name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"meta: {meta_path}")

    from ultralytics import YOLO

    model = YOLO(str(MODEL_CFG))
    model.train(data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                workers=args.workers, seed=args.seed, project=args.project, name=args.name,
                pretrained=False, exist_ok=False, device=args.device)


if __name__ == "__main__":
    main()

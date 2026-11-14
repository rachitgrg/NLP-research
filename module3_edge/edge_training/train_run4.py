# edge_training/train_run4.py
# ─────────────────────────────────────────────────────────────
# Module 3 – run 4 (D-31 plan, WORK.md "Run 4"): start from pretrained
# weights instead of from scratch.  Ask the user before every run.
#
#   finetune  pretrained stock YOLO26n (module2_vision/weights/yolo26n.pt,
#             COCO-80) → our 49 classes.  Ultralytics builds the model from
#             the checkpoint's yaml with nc = 49 and transfers every layer
#             whose name and shape match, then copies the class-logit rows
#             of the head by class name (all 49 are COCO classes: "Remapped
#             49/49 cls head rows"), so nothing starts from scratch.  (run 4a)
#   distill   a student (pico-A r3 config from scratch, or a .pt) trained on
#             the 49 classes with Ultralytics' feature distillation
#             (ultralytics/nn/distill_model.py, `distill_model=<teacher>`,
#             weight `dis`): score-weighted L2 between projected student
#             neck features and the teacher's, weighted by the teacher's
#             class-agnostic max score, so teacher and student may have
#             different class lists.  Teacher = run 4a's best.pt.  (run 4b)
#
# Same data, input size and validation as run 3 (EXP-12):
# yolo_coco2017train_edge49 (96,662 images), imgsz 320, val2017-edge49.
#
# Output: edge_training/runs/<name>/ (gitignored) + <name>_meta.json.
# Never overwrites a run name; nothing is downloaded (OFFLINE_MODE, and
# Ultralytics' AMP check uses the local yolo26n.pt).
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_training\train_run4.py finetune --epochs 1 --name timing_r4a     # timing test
#   ..\.venv\Scripts\python edge_training\train_run4.py finetune --epochs 100 --patience 30
#   ..\.venv\Scripts\python edge_training\train_run4.py distill --teacher edge_training\runs\<r4a>\weights\best.pt
#       --student pico_a_r3 --epochs 200 --patience 50
#   ..\.venv\Scripts\python edge_training\train_run4.py <mode> ... --dry-run   # checks + meta preview, no training
#   add --no-pin-memory if validation crashes with a CUDA "resource already mapped" error (2026-11-14)
#   ..\.venv\Scripts\python edge_training\train_run4.py resume --name <run>   # continue an INTERRUPTED run
#       (same optimizer state, LR schedule and epoch count; pinned memory stays off if the run had it off).
#       A finished run cannot be extended: Ultralytics strips the optimizer from its weights, and a new run
#       from best.pt restarts warm-up and the LR schedule (EXP-12 run 2 lost ~65 epochs that way).
#       So choose --epochs high enough at the start and let --patience stop it.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import DATA_DIR, MODULE2_ROOT  # noqa: E402  (sets the offline flags first)
from edge_training.classes import EDGE_CLASSES  # noqa: E402
from edge_training.make_data_yaml import DATA_YAML_RUN3, TRAIN_REL_RUN3, VAL_REL, write_data_yaml  # noqa: E402
from edge_training.train_pico import (  # noqa: E402
    CONFIGS, RUNS_DIR, _git_commit, _versions, latest_build_report, resume_run, sha256, use_local_amp_weights,
)

STOCK_YOLO26N = MODULE2_ROOT / "weights" / "yolo26n.pt"
DEFAULT_DIS = 6.0                     # Ultralytics default distillation weight (cfg/default.yaml)


def checkpoint_info(path: Path) -> dict:
    """Class names, parameter count and hash of an Ultralytics checkpoint (refuses a missing file)."""
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.torch_utils import get_num_params

    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"{path} not found")
    model, ckpt = load_checkpoint(path)
    names = model.names if isinstance(model.names, list) else [model.names[i] for i in sorted(model.names)]
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size, "params": get_num_params(model),
            "classes": len(names), "names_match_edge49": names == list(EDGE_CLASSES),
            "checkpoint_epoch": ckpt.get("epoch"), "checkpoint_date": ckpt.get("date")}


def check_teacher(info: dict) -> None:
    """The run-4b teacher must already know our 49 classes (a run-4a checkpoint)."""
    if not info["names_match_edge49"]:
        raise SystemExit(f"teacher {info['path']} has {info['classes']} classes that differ from EDGE_CLASSES; "
                         "use the run-4a fine-tuned best.pt")


def student_source(student: str) -> tuple[str, dict]:
    """A pico config name (from scratch) or a .pt checkpoint → (path for YOLO(), description)."""
    if student in CONFIGS:
        return str(CONFIGS[student][0]), {"config": student, "from_scratch": True}
    p = Path(student)
    if p.suffix == ".pt":
        return str(p), {"checkpoint": checkpoint_info(p), "from_scratch": False}
    raise SystemExit(f"--student must be one of {sorted(CONFIGS)} or a .pt file")


def train_kwargs(args: argparse.Namespace, data_yaml: Path) -> dict:
    kw = {"data": str(data_yaml), "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch,
          "workers": args.workers, "seed": args.seed, "project": args.project, "name": args.name,
          "patience": args.patience, "exist_ok": False, "device": args.device}
    if args.mode == "distill":
        kw["distill_model"] = str(Path(args.teacher).resolve())
        kw["dis"] = args.dis
        kw["pretrained"] = False if args.student in CONFIGS else True
    else:
        kw["pretrained"] = True
    return kw


def default_name(args: argparse.Namespace, today: str) -> str:
    if args.mode == "finetune":
        return f"r4a_yolo26n_ft49_{args.imgsz}_{today}"
    stem = args.student if args.student in CONFIGS else Path(args.student).stem
    return f"r4b_{stem}_distill_{args.imgsz}_{today}"


# Modules that bind `build_dataloader` by name at import (detection train + val, incl. distillation).
_PIN_MEMORY_MODULES = ("ultralytics.data", "ultralytics.data.build",
                       "ultralytics.models.yolo.detect.train", "ultralytics.models.yolo.detect.val")


def disable_pin_memory() -> list[str]:
    """Force pin_memory=False in every Ultralytics detection data loader.

    Ultralytics has no setting for it (the validator pins while training).  On this laptop the pin-memory
    thread crashed validation with `CUDA error: resource already mapped` (run-4a timing attempt 4,
    research/LOG.md 2026-11-14).  Returns the patched module names (idempotent).
    """
    import importlib

    from ultralytics.data import build as ul_build

    original = getattr(ul_build.build_dataloader, "_edge_original", ul_build.build_dataloader)

    def build_dataloader_no_pin(*args, **kwargs):
        kwargs["pin_memory"] = False
        return original(*args, **kwargs)

    build_dataloader_no_pin._edge_original = original
    patched = []
    for name in _PIN_MEMORY_MODULES:
        mod = importlib.import_module(name)
        if hasattr(mod, "build_dataloader"):
            mod.build_dataloader = build_dataloader_no_pin
            patched.append(name)
    return patched


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run 4: fine-tune pretrained YOLO26n (4a) or distil a student (4b).")
    ap.add_argument("mode", choices=("finetune", "distill", "resume"),
                    help="resume: continue an interrupted run (--name) from its last.pt")
    ap.add_argument("--epochs", type=int, default=None, help="required for finetune / distill")
    ap.add_argument("--base", default=str(STOCK_YOLO26N), help="finetune: pretrained checkpoint (default stock YOLO26n)")
    ap.add_argument("--teacher", default=None, help="distill: teacher checkpoint (run-4a best.pt)")
    ap.add_argument("--student", default="pico_a_r3", help=f"distill: {sorted(CONFIGS)} (from scratch) or a .pt")
    ap.add_argument("--dis", type=float, default=DEFAULT_DIS, help="distillation loss weight")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--project", default=str(RUNS_DIR))
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-pin-memory", action="store_true",
                    help="turn off pinned memory in the data loaders (workaround for CUDA mapping errors)")
    ap.add_argument("--dry-run", action="store_true", help="run every check and print the meta file; no training")
    return ap


def prepare(args: argparse.Namespace) -> tuple[str, dict, Path]:
    """Every check before training → (model source for YOLO(), meta dict, data yaml)."""
    today = dt.date.today().isoformat()
    args.name = args.name or default_name(args, today)
    run_dir = Path(args.project) / args.name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists; choose another --name (runs are never overwritten).")
    for rel in (TRAIN_REL_RUN3, VAL_REL):
        if not (DATA_DIR / rel).is_dir():
            raise SystemExit(f"missing {DATA_DIR / rel}: run edge_training/build_coco_run3.py first")
    if args.mode == "finetune":
        base = checkpoint_info(Path(args.base))
        source, desc = args.base, {"base": base}
    else:
        if not args.teacher:
            raise SystemExit("distill needs --teacher (run-4a best.pt)")
        teacher = checkpoint_info(Path(args.teacher))
        check_teacher(teacher)
        source, student = student_source(args.student)
        desc = {"teacher": teacher, "student": student, "dis": args.dis}
    data_yaml = DATA_YAML_RUN3
    meta = {"script": "module3_edge/edge_training/train_run4.py", "mode": args.mode, "arguments": vars(args).copy(),
            "model_source": source, **desc, "data_yaml": data_yaml.name,
            "train_set": f"coco2017train ({TRAIN_REL_RUN3})",
            "dataset_build_report": latest_build_report("build_report_run3_*.json"),
            "started": dt.datetime.now().isoformat(timespec="seconds"), "git_commit": _git_commit(),
            "versions": _versions()}
    return source, meta, data_yaml


def resume_pin_memory_off(project: Path, name: str, flag: bool) -> bool:
    """A resumed run keeps pinned memory off if the flag is given or the original run had it off (meta file)."""
    meta_path = Path(project) / f"{name}_meta.json"
    if flag:
        return True
    if meta_path.is_file():
        return bool(json.loads(meta_path.read_text(encoding="utf-8")).get("pin_memory_disabled_in"))
    return False


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "resume":
        if not args.name:
            raise SystemExit("resume needs --name <run name> (a run folder in --project)")
        if resume_pin_memory_off(Path(args.project), args.name, args.no_pin_memory):
            print("pin memory off in:", disable_pin_memory())
        resume_run(Path(args.project), args.name)    # same settings, optimizer and LR schedule; logged in the meta
        return 0
    if args.epochs is None:
        raise SystemExit(f"{args.mode} needs --epochs")
    source, meta, data_yaml = prepare(args)
    if args.dry_run:
        print(json.dumps(meta, indent=2, default=str))
        print("dry run: no training started")
        return 0
    write_data_yaml(data_yaml, train_rel=TRAIN_REL_RUN3)
    use_local_amp_weights()
    if args.no_pin_memory:
        meta["pin_memory_disabled_in"] = disable_pin_memory()
    Path(args.project).mkdir(parents=True, exist_ok=True)
    meta_path = Path(args.project) / f"{args.name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"meta: {meta_path}")
    from ultralytics import YOLO

    YOLO(source).train(**train_kwargs(args, data_yaml))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

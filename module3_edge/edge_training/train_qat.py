# edge_training/train_qat.py
# ─────────────────────────────────────────────────────────────
# Module 3 – Quantization-Aware Fine-Tuning (QAT) for r4a + neck taps
# (GPU_FUTURE_WORK.md P0; addresses review.md C1 & M1).
#
# Starts from r4a's converged 49-class checkpoint (best.pt) and fine-tunes
# with:
#   1. Per-channel symmetric int8 STE fake-quantization on Conv2d weights
#      (active during training only; standard Conv2d params/keys kept intact
#      so EMA and Ultralytics best.pt export cleanly to ONNX/onnx2tf/Vela).
#   2. Per-tensor asymmetric int8 STE fake-quantization (EMA min/max) on
#      neck feature outputs feeding Detect (feat_p3, feat_p4) and Conv
#      activations.
#   3. GPU-light camera-blur + exposure/gamma augmentations in preprocess_batch
#      for cross-camera webcam robustness (OwnCheck).
#
# Usage (from project root or module3_edge/):
#   .\.venv\Scripts\python module3_edge/edge_training/train_qat.py --epochs 20 --batch 32 --workers 2 --no-pin-memory
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import DATA_DIR  # noqa: E402
from edge_training.make_data_yaml import DATA_YAML_RUN3, TRAIN_REL_RUN3, VAL_REL, write_data_yaml  # noqa: E402
from edge_training.train_pico import (  # noqa: E402
    RUNS_DIR, _git_commit, _versions, latest_build_report, use_local_amp_weights,
)
from edge_training.train_run4 import checkpoint_info, check_teacher, disable_pin_memory  # noqa: E402

DEFAULT_R4A = RUNS_DIR / "r4a_yolo26n_ft49_320" / "weights" / "best.pt"


def fake_quant_weight_per_channel(w):
    """Per-output-channel symmetric int8 STE fake-quantization."""
    import torch

    wf = w.float()
    scale = wf.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / 127.0
    wq = torch.clamp(torch.round(wf / scale), -127.0, 127.0) * scale
    return (wf + (wq - wf).detach()).to(w.dtype)


class ActivationFakeQuantHook:
    """Forward hook applying EMA-tracked asymmetric int8 STE fake-quantization during training."""

    def __init__(self, momentum: float = 0.02):
        self.momentum = momentum
        self.r_min = None
        self.r_max = None

    def __call__(self, module, inputs, output):
        import torch

        if not module.training or not isinstance(output, torch.Tensor):
            return output
        xf = output.float()
        with torch.no_grad():
            cur_min = xf.amin()
            cur_max = xf.amax()
            if not (torch.isfinite(cur_min) and torch.isfinite(cur_max)):
                return output
            if self.r_min is None:
                self.r_min = cur_min.clone()
                self.r_max = cur_max.clone()
            else:
                m = self.momentum
                self.r_min.mul_(1.0 - m).add_(cur_min, alpha=m)
                self.r_max.mul_(1.0 - m).add_(cur_max, alpha=m)
            lo = self.r_min
            hi = torch.maximum(self.r_max, lo + 1e-5)
            scale = (hi - lo) / 255.0
            zp = torch.round(-lo / scale) - 128.0
        q = torch.clamp(torch.round(xf / scale + zp), -128.0, 127.0)
        xq = (q - zp) * scale
        return (xf + (xq - xf).detach()).to(output.dtype)


def attach_qat(model, neck_only_act: bool = False) -> dict:
    """Attach STE weight fake-quant to Conv2d and activation fake-quant to neck/Conv modules."""
    import torch.nn as nn
    import torch.nn.functional as F
    from ultralytics.nn.modules import Conv, Detect

    n_conv = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and not getattr(m, "_qat_patched", False):
            def _qat_forward(self, x):
                if self.training:
                    w = fake_quant_weight_per_channel(self.weight)
                    b = self.bias.to(x.dtype) if self.bias is not None else None
                    return F.conv2d(x, w.to(x.dtype), b, self.stride, self.padding, self.dilation, self.groups)
                return self._conv_forward(x, self.weight, self.bias)

            m.forward = types.MethodType(_qat_forward, m)
            m._qat_patched = True
            n_conv += 1

    n_act_hooks = 0
    head = next((m for m in model.modules() if isinstance(m, Detect)), None)
    neck_indices = list(head.f)[:2] if head is not None else []
    hooked_ids: set[int] = set()
    if hasattr(model, "model"):
        for idx in neck_indices:
            mod = model.model[idx]
            if id(mod) not in hooked_ids:
                mod.register_forward_hook(ActivationFakeQuantHook(momentum=0.02))
                hooked_ids.add(id(mod))
                n_act_hooks += 1
        if not neck_only_act:
            # Hook unique Conv blocks rather than nn.SiLU (Ultralytics shares default_act instances).
            for m in model.model.modules():
                if isinstance(m, Conv) and id(m) not in hooked_ids:
                    m.register_forward_hook(ActivationFakeQuantHook(momentum=0.02))
                    hooked_ids.add(id(m))
                    n_act_hooks += 1
    return {"qat_conv2d": n_conv, "qat_act_hooks": n_act_hooks, "neck_indices": neck_indices}


def apply_camera_augment(imgs, blur_prob: float = 0.20, exposure_prob: float = 0.35):
    """Apply lightweight GPU-fast webcam blur and gamma/gain exposure jitter to (B, C, H, W) in [0, 1]."""
    import torch
    import torch.nn.functional as F

    b = imgs.shape[0]
    if b == 0:
        return imgs
    orig_dtype = imgs.dtype
    with torch.amp.autocast(device_type=imgs.device.type, enabled=False):
        out = imgs.float()
        if blur_prob > 0:
            mask = torch.rand(b, device=imgs.device) < blur_prob
            if mask.any():
                sub = out[mask]
                # Separable 3x3 Gaussian-like smoothing ([1, 2, 1] / 4)
                k1 = torch.tensor([0.25, 0.5, 0.25], device=imgs.device, dtype=torch.float32)
                k2 = (k1[:, None] * k1[None, :]).view(1, 1, 3, 3).repeat(sub.shape[1], 1, 1, 1)
                blurred = F.conv2d(F.pad(sub, (1, 1, 1, 1), mode="reflect"), k2, groups=sub.shape[1])
                out = out.clone()
                out[mask] = blurred.to(torch.float32)
        if exposure_prob > 0:
            mask = torch.rand(b, device=imgs.device) < exposure_prob
            if mask.any():
                n_m = int(mask.sum().item())
                gamma = torch.empty((n_m, 1, 1, 1), device=imgs.device, dtype=torch.float32).uniform_(0.75, 1.35)
                gain = torch.empty((n_m, 1, 1, 1), device=imgs.device, dtype=torch.float32).uniform_(0.80, 1.20)
                out = out.clone()
                out[mask] = torch.clamp((out[mask].clamp(1e-4, 1.0) ** gamma) * gain, 0.0, 1.0)
    return out.to(orig_dtype)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="QAT fine-tuning for r4a + neck taps (GPU_FUTURE_WORK P0).")
    ap.add_argument("--base", type=Path, default=DEFAULT_R4A, help="r4a 49-class checkpoint (best.pt)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr0", type=float, default=1e-4)
    ap.add_argument("--lrf", type=float, default=0.05)
    ap.add_argument("--optimizer", default="AdamW")
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--close-mosaic", type=int, default=5)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--project", type=Path, default=RUNS_DIR)
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-pin-memory", action="store_true", help="disable dataloader pin_memory (WDDM fix)")
    ap.add_argument("--no-cam-aug", action="store_true", help="disable webcam blur/exposure augmentation")
    ap.add_argument("--neck-only-act", action="store_true", help="fake-quant activations only on neck taps P3/P4")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    today = dt.date.today().isoformat()
    args.name = args.name or f"r4a_qat_{args.imgsz}_{today}"
    run_dir = Path(args.project) / args.name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists; pass another --name (runs are never overwritten)")
    for rel in (TRAIN_REL_RUN3, VAL_REL):
        if not (DATA_DIR / rel).is_dir():
            raise SystemExit(f"missing {DATA_DIR / rel}: run edge_training/build_coco_run3.py first")
    base_info = checkpoint_info(args.base)
    check_teacher(base_info)

    meta = {
        "script": "module3_edge/edge_training/train_qat.py",
        "mode": "qat_finetune",
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "base": base_info,
        "data_yaml": DATA_YAML_RUN3.name,
        "train_set": f"coco2017train ({TRAIN_REL_RUN3})",
        "dataset_build_report": latest_build_report("build_report_run3_*.json"),
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "versions": _versions(),
    }
    if args.dry_run:
        print(json.dumps(meta, indent=2, default=str))
        print("dry run: no training started")
        return 0

    from ultralytics.models.yolo.detect import DetectionTrainer

    write_data_yaml(DATA_YAML_RUN3, train_rel=TRAIN_REL_RUN3)
    use_local_amp_weights()
    if args.no_pin_memory:
        meta["pin_memory_disabled_in"] = disable_pin_memory()
    Path(args.project).mkdir(parents=True, exist_ok=True)
    meta_path = Path(args.project) / f"{args.name}_meta.json"

    class QATDetectionTrainer(DetectionTrainer):
        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            if not args.no_cam_aug and getattr(self.model, "training", True):
                batch["img"] = apply_camera_augment(batch["img"])
            return batch

    def _on_train_start(tr):
        qat_info = attach_qat(tr.model, neck_only_act=args.neck_only_act)
        meta["qat"] = qat_info
        meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        print(f"[QAT] attached on_train_start: {qat_info}", flush=True)

    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    overrides = {
        "model": str(args.base),
        "data": str(DATA_YAML_RUN3),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "optimizer": args.optimizer,
        "warmup_epochs": args.warmup_epochs,
        "close_mosaic": args.close_mosaic,
        "patience": args.patience,
        "seed": args.seed,
        "fraction": args.fraction,
        "project": str(args.project),
        "name": args.name,
        "exist_ok": False,
        "cos_lr": True,
        "hsv_v": 0.5,
        "hsv_s": 0.7,
        "cls_remap": False,
    }
    if args.device is not None:
        overrides["device"] = args.device

    trainer = QATDetectionTrainer(overrides=overrides)
    trainer.add_callback("on_train_start", _on_train_start)
    trainer.train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

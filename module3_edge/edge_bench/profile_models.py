# edge_bench/profile_models.py
# ─────────────────────────────────────────────────────────────
# Module 3 – size and speed of every detector, one method for all
# (WORK.md M6 step 4, EXP-15).
#
#   params        parameters of the network as it runs (after Ultralytics'
#                 fuse on the first call)
#   gflops        FLOPs / 1e9 counted by torch.utils.flop_counter.
#                 FlopCounterMode for one forward pass on the input the model
#                 really gets for a 640 × 480 frame (Ultralytics letterbox:
#                 imgsz × 0.75·imgsz rounded up to 32, e.g. 320 × 256;
#                 torchvision: the frame, resized inside the model).
#                 FlopCounterMode counts a multiply-add as 2 FLOPs.
#   fp32_mb       size of the saved fp32 state_dict
#   latency       batch 1, 10 warm-up runs, median of 50:
#                 forward = network only on a tensor of that size;
#                 end_to_end = detect() on a real 640 × 480 val2017 image
#                 (pre-processing, network, post-processing / NMS);
#                 CPU with torch.set_num_threads(1), then GPU (synchronised)
#
# Latency is refused while another process uses the GPU (e.g. pico-A
# training): numbers would be wrong.  --allow-busy overrides (marked in
# the output).
#
# Output (never overwrites): research/experiments/2026-11-10_detector_comparison/
#   profile_<stamp>.csv / .json
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_bench\profile_models.py --pico <best.pt>
#   ..\.venv\Scripts\python edge_bench\profile_models.py --models yolo26n_320 --no-latency
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_bench.evaluate_detectors import OUT_DIR, _write_csv, build, model_specs, pico_weights, r4a_weights  # noqa: E402
from edge_config.config import DATA_DIR, MODULE_ROOT  # noqa: E402

FRAME_W, FRAME_H = 640, 480
WARMUP, RUNS = 10, 50


def letterbox_shape(imgsz: int, w: int = FRAME_W, h: int = FRAME_H, stride: int = 32) -> tuple[int, int]:
    """(height, width) of Ultralytics' minimal letterbox for a w × h frame at imgsz."""
    r = imgsz / max(w, h)
    nw, nh = round(w * r), round(h * r)
    return math.ceil(nh / stride) * stride, math.ceil(nw / stride) * stride


def other_gpu_processes() -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [l.strip() for l in out.splitlines() if l.strip() and not l.strip().startswith(str(os.getpid()))]


def count_flops(module, example) -> int:
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        module(example)
    return int(fc.get_total_flops())


def state_dict_mb(module) -> float:
    import torch

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.pt"
        torch.save({k: v.float() if v.is_floating_point() else v for k, v in module.state_dict().items()}, p)
        return p.stat().st_size / 1e6


def median_ms(fn, sync=None) -> float:
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(RUNS):
        if sync:
            sync()
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def profile_one(name: str, spec: dict, image, latency: bool) -> dict:
    import torch

    row: dict = {"model": name}
    devices = ["cpu"] + (["0"] if latency and torch.cuda.is_available() else [])
    for dev in devices:
        det = build(spec, "cuda:0" if (dev == "0" and spec["kind"] == "torchvision") else dev)
        det.detect(image)                                    # first call: fuse / lazy init
        net = det.torch_module()
        if spec["kind"] == "ultralytics":
            h, w = letterbox_shape(spec["imgsz"])
            x = det.example_input(h, w).to("cuda:0" if dev == "0" else "cpu")
            if next(net.parameters()).dtype == torch.float16:
                x = x.half()
            row["input_hw"] = f"{h}x{w}"
        else:
            x = det.example_input(FRAME_H, FRAME_W)
            row["input_hw"] = f"{FRAME_H}x{FRAME_W} (resized inside)"
        if dev == "cpu":
            row["params"] = sum(p.numel() for p in net.parameters())
            row["gflops"] = round(count_flops(net, x) / 1e9, 4)
            row["fp32_mb"] = round(state_dict_mb(net), 2)
        if not latency:
            continue
        sync = torch.cuda.synchronize if dev == "0" else None
        if dev == "cpu":
            torch.set_num_threads(1)
        with torch.no_grad():
            row[f"{'gpu' if dev == '0' else 'cpu1t'}_forward_ms"] = round(median_ms(lambda: net(x), sync), 2)
        row[f"{'gpu' if dev == '0' else 'cpu1t'}_end_to_end_ms"] = round(median_ms(lambda: det.detect(image), sync), 2)
        torch.set_num_threads(os.cpu_count() or 1)
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Params, FLOPs, size and latency of every detector.")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--pico", default=None)
    ap.add_argument("--r4a", default=None, help="run-4a fine-tuned weights (adds r4a_320)")
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--allow-busy", action="store_true", help="measure latency although the GPU is in use")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: the EXP-15 folder; use a scratch folder for smoke tests)")
    args = ap.parse_args(argv)
    out_dir = args.out or OUT_DIR

    import cv2
    import torch
    import torchvision
    import ultralytics

    r4a = r4a_weights(args.r4a, bool(args.models and "r4a_320" in args.models))
    names = args.models or list(model_specs(None, r4a=r4a))
    pico = pico_weights(args.pico, any(n.startswith("pico") for n in names))
    specs = model_specs(pico, r4a=r4a)
    busy = other_gpu_processes()
    latency = not args.no_latency
    if latency and busy and not args.allow_busy:
        raise SystemExit(f"GPU in use by {busy}: latency would be wrong. Wait, or use --no-latency / --allow-busy.")
    image = cv2.imread(str(sorted((DATA_DIR / "yolo_val2017_edge49" / "images" / "val").glob("*.jpg"))[0]))
    image = cv2.resize(image, (FRAME_W, FRAME_H))
    rows = []
    for n in names:
        print(f"{n} …", flush=True)
        rows.append(profile_one(n, specs[n], image, latency))
        print("  ", rows[-1], flush=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    cpath, jpath = out_dir / f"profile_{stamp}.csv", out_dir / f"profile_{stamp}.json"
    if cpath.exists():
        raise SystemExit(f"{cpath} exists")
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(cpath, rows)
    meta = {"script": "module3_edge/edge_bench/profile_models.py", "date": dt.datetime.now().isoformat(timespec="seconds"),
            "pico_weights": str(pico) if pico else "", "latency_measured": latency,
            "gpu_busy_during_latency": bool(busy) if latency else None, "gpu_processes": busy,
            "flops_convention": "torch FlopCounterMode, 2 FLOPs per multiply-add, GFLOPs = FLOPs / 1e9",
            "latency_method": f"batch 1, {WARMUP} warm-up, median of {RUNS}; CPU torch.set_num_threads(1)",
            "machine": {"cpu": platform.processor(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""},
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "torchvision": torchvision.__version__, "ultralytics": ultralytics.__version__},
            "rows": rows}
    jpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {cpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

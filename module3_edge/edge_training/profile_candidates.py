# edge_training/profile_candidates.py
# ─────────────────────────────────────────────────────────────
# Module 3 – size, compute and working memory of candidate pico-A
# configurations before the next training run (EXP-12 run 3 design,
# 2026-11-09).  No training, no data, CPU only.
#
# For every candidate × input size (h × w) it reports:
#   params_train   parameters of the model as trained (both heads)
#   params_deploy  parameters after model.fuse() (BN folded, the unused
#                  one-to-many head removed) = what a chip would store
#   gflops         Ultralytics get_flops (THOP, 2 × MACs) at h × w,
#                  deploy model
#   weights_int8_bytes   estimate: 1 byte per deploy parameter (biases
#                  are int32 on most runtimes, so the real file is a
#                  little larger)
#   peak_act_int8_bytes  peak working memory for activations at int8:
#                  the forward pass is replayed op by op (aten level)
#                  and, at every op, the sizes of all activation tensors
#                  still needed later are summed; the maximum over all
#                  ops is reported.  Model of a memory planner: a
#                  tensor's buffer is freed after its last use, an op's
#                  output never overlaps its live inputs, views share
#                  their base buffer, and a unary activation (SiLU,
#                  sigmoid, …) applied to a tensor that is not used
#                  again shares that tensor's buffer (fused with the
#                  conv, as int8 runtimes do).  Weights are not counted.
#                  1 element = 1 byte, the input image included.
#   largest_op_int8_bytes  the largest (inputs + output) of a single op:
#                  a lower bound that any planner needs.
# Board budgets are the user's figures (2026-11-09): ESP32-S3 512 KB
# internal SRAM (+ up to 8 MB PSRAM); Grove Vision AI V2 2.5 MB SRAM,
# no PSRAM.  They are printed as reference columns, not verified here
# (datasheets are fetched in M7).
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_training\profile_candidates.py --out <folder>
# Writes <folder>/pico_candidates_<YYYY-MM-DD_HHMMSS>.json and .csv
# (never overwrites).
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import MODULE_ROOT  # noqa: E402  (sets the offline flags first)
from edge_training.classes import EDGE_CLASSES  # noqa: E402

PICO_CFG = MODULE_ROOT / "edge_training" / "pico_a.yaml"

# name → (depth, width, max_channels, stem_out_channels or None)
# stem_out_channels: force layer 0's output channels (after scaling) to
# this value by rewriting its yaml argument; None keeps the yaml value.
CANDIDATES: dict[str, tuple[float, float, int, int | None]] = {
    "A_pico_now":       (0.33, 0.125, 512, None),   # current pico-A
    "B_deep_x2":        (0.33, 0.125, 1024, None),  # only the deep (capped) layers get 2× channels
    "C_width_0.1875":   (0.33, 0.1875, 512, None),  # plain 1.5× width
    "C8_width_0.1875_stem8": (0.33, 0.1875, 512, 8),  # as C, first layer kept at 8 channels
    "D_width_0.1875_deep": (0.33, 0.1875, 1024, None),
    "D8_width_0.1875_deep_stem8": (0.33, 0.1875, 1024, 8),
    "E_deep_x2_depth1.0": (1.0, 0.125, 1024, None),  # as B, 2 blocks per C3k2 instead of 1 (0.67 still rounds to 1)
}
INPUT_SIZES: list[tuple[int, int]] = [(224, 224), (256, 320), (320, 320)]   # (h, w); 256 = QVGA 240 rows padded to stride 32

ESP32S3_SRAM_BYTES = 512 * 1024        # user, 2026-11-09
GROVE_V2_SRAM_BYTES = int(2.5 * 1024 * 1024)  # user, 2026-11-09 ("2.5 MB")

UNARY_FUSABLE = {"silu", "silu_", "sigmoid", "sigmoid_", "relu", "relu_", "hardswish", "hardswish_",
                 "hardsigmoid", "hardsigmoid_", "gelu", "tanh"}


# ── configuration ───────────────────────────────────────────────────────

def candidate_cfg(depth: float, width: float, max_channels: int, stem_out: int | None,
                  base_cfg: Path = PICO_CFG, nc: int = len(EDGE_CLASSES)) -> dict:
    """pico_a.yaml as a dict with a different scale (and optionally a narrower stem)."""
    from ultralytics.nn.tasks import yaml_model_load

    d = copy.deepcopy(yaml_model_load(str(base_cfg)))
    d["nc"] = nc
    d["scales"] = {"n": [depth, width, max_channels]}
    d["scale"] = "n"
    if stem_out is not None:
        frm, rep, mod, args = d["backbone"][0]
        if mod != "Conv":
            raise ValueError(f"layer 0 is {mod}, expected Conv")
        # parse_model: c2 = make_divisible(min(c2, max_channels) * width, 8); pick c2 so that this equals stem_out
        args = list(args)
        args[0] = stem_out / width
        d["backbone"][0] = [frm, rep, mod, args]
    return d


def build(cfg: dict):
    from ultralytics.nn.tasks import DetectionModel

    return DetectionModel(copy.deepcopy(cfg), nc=cfg["nc"], verbose=False)


# ── activation liveness ─────────────────────────────────────────────────

@dataclass
class OpRecord:
    name: str
    inputs: list[int]    # storage keys
    outputs: list[int]


def trace_ops(model, x):
    """Run model(x) under a dispatch mode; return (ops, sizes, param_keys, input_key, output_keys).

    Every tensor seen is kept alive until the end so storage addresses are never
    reused during the trace (the keys stay unique).
    """
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    keep: list = []
    sizes: dict[int, int] = {}

    def key(t) -> int:
        st = t.untyped_storage()
        k = st.data_ptr()
        n = st.nbytes() // max(t.element_size(), 1)
        sizes[k] = max(sizes.get(k, 0), n)
        keep.append(t)
        return k

    ops: list[OpRecord] = []

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            ins = [key(a) for a in tree_flatten((args, kwargs))[0] if isinstance(a, torch.Tensor)]
            outs = [key(o) for o in tree_flatten(out)[0] if isinstance(o, torch.Tensor)]
            ops.append(OpRecord(func.overloadpacket.__name__, ins, outs))
            return out

    param_keys = {p.untyped_storage().data_ptr() for p in model.parameters()}
    param_keys |= {b.untyped_storage().data_ptr() for b in model.buffers()}
    input_key = key(x)
    with torch.no_grad(), Recorder():
        y = model(x)
    output_keys = [key(t) for t in tree_flatten(y)[0] if isinstance(t, torch.Tensor)]
    return ops, sizes, param_keys, input_key, output_keys


def peak_memory(ops: list[OpRecord], sizes: dict[int, int], param_keys: set[int],
                input_key: int, output_keys: list[int]) -> dict:
    """Peak of summed live activation sizes over the op sequence (see header)."""
    n = len(ops)
    first: dict[int, int] = {input_key: -1}
    last: dict[int, int] = {input_key: -1}
    for i, op in enumerate(ops):
        for k in op.inputs:
            if k in param_keys:
                continue
            last[k] = i
            first.setdefault(k, i)
        for k in op.outputs:
            if k in param_keys:
                continue
            first.setdefault(k, i)
            last[k] = max(last.get(k, i), i)
    for k in output_keys:
        if k in last:
            last[k] = n

    # union: unary activation output shares the buffer of an input that dies here
    parent: dict[int, int] = {}

    def find(k: int) -> int:
        while parent.get(k, k) != k:
            k = parent[k]
        return k

    for i, op in enumerate(ops):
        if op.name not in UNARY_FUSABLE:
            continue
        acts_in = [k for k in op.inputs if k not in param_keys]
        acts_out = [k for k in op.outputs if k not in param_keys]
        if len(acts_in) == 1 and len(acts_out) == 1 and acts_in[0] != acts_out[0]:
            a, b = acts_in[0], acts_out[0]
            if last.get(a) == i and sizes[a] == sizes[b]:
                parent[find(b)] = find(a)

    buf_first: dict[int, int] = {}
    buf_last: dict[int, int] = {}
    buf_size: dict[int, int] = {}
    for k in first:
        r = find(k)
        buf_first[r] = min(buf_first.get(r, first[k]), first[k])
        buf_last[r] = max(buf_last.get(r, last[k]), last[k])
        buf_size[r] = max(buf_size.get(r, 0), sizes[k])

    peak, peak_at = 0, -1
    for i in range(-1, n):
        live = sum(buf_size[r] for r in buf_size if buf_first[r] <= i <= buf_last[r])
        if live > peak:
            peak, peak_at = live, i

    largest, largest_at = 0, -1
    for i, op in enumerate(ops):
        bufs = {find(k) for k in op.inputs + op.outputs if k not in param_keys}
        s = sum(buf_size[r] for r in bufs)
        if s > largest:
            largest, largest_at = s, i

    def label(i: int) -> str:
        return "input" if i < 0 else f"{i}:{ops[i].name}"

    return {"peak_act_int8_bytes": peak, "peak_at_op": label(peak_at),
            "largest_op_int8_bytes": largest, "largest_op": label(largest_at),
            "input_int8_bytes": sizes[input_key], "n_ops": n}


def profile(cfg: dict, hw: tuple[int, int]) -> dict:
    import torch
    from ultralytics.utils.torch_utils import get_flops, get_num_params

    model = build(cfg)
    params_train = get_num_params(model)
    model.eval()
    model.fuse(verbose=False)
    params_deploy = get_num_params(model)
    gflops = round(get_flops(model, list(hw)), 4)
    x = torch.zeros(1, 3, *hw)
    mem = peak_memory(*trace_ops(model, x))
    stem_ch = model.model[0].conv.out_channels
    return {"h": hw[0], "w": hw[1], "params_train": params_train, "params_deploy": params_deploy,
            "gflops": gflops, "weights_int8_bytes": params_deploy, "stem_channels": stem_ch, **mem}


# ── run ─────────────────────────────────────────────────────────────────

def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=MODULE_ROOT).stdout.strip()
    except OSError:
        return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path, help="output folder (created if missing)")
    ap.add_argument("--with-yolo26n", action="store_true", help="also profile stock YOLO26n (80 classes) as a reference")
    args = ap.parse_args(argv)

    import torch
    import ultralytics

    rows = []
    cands = dict(CANDIDATES)
    for name, (d, w, mc, stem) in cands.items():
        cfg = candidate_cfg(d, w, mc, stem)
        for hw in INPUT_SIZES:
            r = {"candidate": name, "depth": d, "width": w, "max_channels": mc, "stem_override": stem,
                 **profile(cfg, hw)}
            rows.append(r)
            print(f"{name:28s} {hw[0]}x{hw[1]}  params {r['params_deploy']:>9,}  GFLOPs {r['gflops']:.3f}  "
                  f"peak {r['peak_act_int8_bytes'] / 1024:7.1f} KiB ({r['peak_at_op']})  "
                  f"largest-op {r['largest_op_int8_bytes'] / 1024:7.1f} KiB", flush=True)
    if args.with_yolo26n:
        from ultralytics.nn.tasks import yaml_model_load

        cfg = yaml_model_load("yolo26n.yaml")
        cfg["nc"] = 80
        for hw in INPUT_SIZES:
            r = {"candidate": "ref_yolo26n_coco80", "depth": 0.5, "width": 0.25, "max_channels": 1024,
                 "stem_override": None, **profile(cfg, hw)}
            rows.append(r)
            print(f"{'ref_yolo26n_coco80':28s} {hw[0]}x{hw[1]}  params {r['params_deploy']:>9,}  "
                  f"GFLOPs {r['gflops']:.3f}  peak {r['peak_act_int8_bytes'] / 1024:7.1f} KiB", flush=True)

    for r in rows:
        total = r["weights_int8_bytes"] + r["peak_act_int8_bytes"]
        r["weights_plus_peak_int8_bytes"] = total
        r["peak_fits_esp32s3_sram"] = r["peak_act_int8_bytes"] <= ESP32S3_SRAM_BYTES
        r["total_fits_grove_v2_sram"] = total <= GROVE_V2_SRAM_BYTES

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    jpath = args.out / f"pico_candidates_{stamp}.json"
    cpath = args.out / f"pico_candidates_{stamp}.csv"
    if jpath.exists() or cpath.exists():
        raise SystemExit(f"{jpath} exists; refusing to overwrite")
    meta = {
        "script": "module3_edge/edge_training/profile_candidates.py",
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "ultralytics": ultralytics.__version__},
        "base_cfg": "module3_edge/edge_training/pico_a.yaml", "nc": len(EDGE_CLASSES),
        "input_sizes_hw": INPUT_SIZES,
        "budgets_bytes_user_2026_11_09": {"esp32s3_internal_sram": ESP32S3_SRAM_BYTES,
                                          "grove_vision_ai_v2_sram": GROVE_V2_SRAM_BYTES},
        "method": "see the header of the script (deploy model after fuse(); int8 = 1 byte per element; "
                  "peak = max over aten ops of live activation buffers; weights estimate = 1 byte/param)",
        "rows": rows,
    }
    jpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with cpath.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {jpath}\nwrote {cpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

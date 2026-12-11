# edge_export/grove.py
# ─────────────────────────────────────────────────────────────
# Module 3 – shared pieces of the Grove Vision AI V2 path (WORK.md M7,
# D-31, EXP-16).
#
#   board input      QVGA frame letterboxed to 256 × 320 (h × w, D-27)
#   detector export  Ultralytics model → ONNX with the one-to-many head cut
#                    before decoding: six outputs, box distances (4 ch) and
#                    class logits (nc ch) for strides 8 / 16 / 32, each with
#                    its own int8 scale.  Decoding (anchors, distances →
#                    xywh, sigmoid) and NMS run on the board's CPU
#                    (decode_levels).  The first build kept Ultralytics'
#                    in-graph decoding with boxes divided by the input size
#                    (as its INT8 LiteRT export does); its int8 boxes
#                    collapsed to 0, so it was replaced (2026-11-12, EXP-16).
#                    YOLO26 has no DFL (reg_max 1).
#   int8             onnx2tf (per-channel, full-integer) with our own
#                    calibration array.  Ultralytics' TFLite export refuses
#                    Windows ("LiteRT export only supported on Linux x86
#                    and macOS"), so onnx2tf is called directly.  A local
#                    test array is always passed: without it onnx2tf
#                    downloads a sample file from GitHub (network + pickle).
#   Vela             ethos-u55-64 with Himax's WiseEye2 config
#                    (himax_vela.ini, copied unchanged from
#                    github.com/HimaxWiseEyePlus/YOLOv8_on_WE2, vela/,
#                    2026-11-12): weights in off-chip flash, arena in SRAM.
#
# Run these with .venv-chip (TensorFlow, onnx2tf, Vela); the pure helpers
# (letterbox maths, quantisation, decoding, summary parsing) are tested
# under .venv too.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

EXPORT_DIR = Path(__file__).resolve().parent
HIMAX_VELA_INI = EXPORT_DIR / "himax_vela.ini"
GROVE_INPUT_HW: tuple[int, int] = (256, 320)
VELA_ACCELERATOR = "ethos-u55-64"
VELA_SYSTEM_CONFIG = "My_Sys_Cfg"
VELA_MEMORY_MODE = "My_Mem_Mode_Parent"
ONNX_OPSET = 18

# Board budget (D-31): HX6538 spec list as reported by CNX Software (2024-01-19,
# https://www.cnx-software.com/2024/01/19/16-grove-vision-ai-v2-module-features-wiseeye2-hx6538-arm-cortex-m55-ethos-u55-ai-microcontroller/)
# and the Seeed wiki (https://wiki.seeedstudio.com/grove_vision_ai_v2a/).
GROVE_SRAM_KIB = 2432
GROVE_FLASH_KIB = 16 * 1024
LATENCY_TARGET_MS = 200.0             # user decision 2026-11-12 (≥ 5 FPS), D-31


# ── preprocessing and decoding (pure, tested) ─────────────────
def letterbox(image_bgr: np.ndarray, hw: tuple[int, int] = GROVE_INPUT_HW) -> np.ndarray:
    """BGR uint8 image → RGB float32 (h, w, 3) in 0–1, aspect kept, centred grey (114) padding
    (Ultralytics LetterBox with auto=False, the board's fixed input)."""
    import cv2

    h0, w0 = image_bgr.shape[:2]
    r = min(hw[0] / h0, hw[1] / w0)
    nh, nw = int(round(h0 * r)), int(round(w0 * r))
    img = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h0, w0) else image_bgr
    top = int(round((hw[0] - nh) / 2 - 0.1))
    left = int(round((hw[1] - nw) / 2 - 0.1))
    out = np.full((hw[0], hw[1], 3), 114, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = img
    return out[:, :, ::-1].astype(np.float32) / 255.0


def unletterbox_xyxy(boxes: np.ndarray, hw: tuple[int, int], orig_hw: tuple[int, int]) -> np.ndarray:
    """xyxy boxes in letterboxed pixels → original image pixels (inverse of letterbox), clipped."""
    h0, w0 = orig_hw
    r = min(hw[0] / h0, hw[1] / w0)
    pad_x = (hw[1] - round(w0 * r)) / 2
    pad_y = (hw[0] - round(h0 * r)) / 2
    b = boxes.astype(float).copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - pad_x) / r
    b[:, [1, 3]] = (b[:, [1, 3]] - pad_y) / r
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w0)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h0)
    return b


def quantize(x: np.ndarray, scale: float, zero_point: int, dtype=np.int8) -> np.ndarray:
    info = np.iinfo(dtype)
    return np.clip(np.round(x / scale + zero_point), info.min, info.max).astype(dtype)


def dequantize(q: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    return (q.astype(np.float32) - zero_point) * scale


def decode(raw_px: np.ndarray, conf: float, iou: float, max_det: int) -> np.ndarray:
    """(1, 4 + nc, n) pixel xywh + class scores → (k, 6) xyxy, score, class after class-wise NMS
    (Ultralytics' non_max_suppression, the validator's rule)."""
    import torch
    from ultralytics.utils.nms import non_max_suppression

    out = non_max_suppression(torch.from_numpy(raw_px), conf_thres=conf, iou_thres=iou, max_det=max_det)[0]
    return out.cpu().numpy()


def resolve_manifest_path(module_root: Path, rel_or_abs: str | Path) -> Path:
    """Resolve a manifest path across Windows and POSIX hosts."""
    p = Path(str(rel_or_abs).replace("\\", "/"))
    return p if p.is_absolute() else module_root / p


def level_shapes(hw: tuple[int, int], strides: tuple[int, ...] = (8, 16, 32)) -> list[tuple[int, int]]:
    return [(hw[0] // s, hw[1] // s) for s in strides]


def decode_levels(boxes: list[np.ndarray], logits: list[np.ndarray], strides: tuple[int, ...] = (8, 16, 32)) -> np.ndarray:
    """Raw head outputs per level, NCHW (1, 4, h, w) distances (grid units, ltrb) and (1, nc, h, w) logits →
    (1, 4 + nc, anchors) pixel xywh + sigmoid scores, anchors in Ultralytics' order (level, row, column)
    (make_anchors with offset 0.5, dist2bbox, × stride)."""
    out = []
    for b, c, s in zip(boxes, logits, strides):
        _, _, h, w = b.shape
        ay, ax = np.meshgrid(np.arange(h, dtype=np.float32) + 0.5, np.arange(w, dtype=np.float32) + 0.5, indexing="ij")
        ax, ay = ax.reshape(-1), ay.reshape(-1)
        l, t, r, bt = (b[0, k].reshape(-1) for k in range(4))
        x1, y1, x2, y2 = ax - l, ay - t, ax + r, ay + bt
        xywh = np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]) * s
        scores = 1.0 / (1.0 + np.exp(-c[0].reshape(c.shape[1], -1)))
        out.append(np.concatenate([xywh, scores], 0))
    return np.concatenate(out, 1)[None].astype(np.float32)


# ── export (needs torch / ultralytics / onnx) ─────────────────
def raw_head_forward(head, with_features: bool = False):
    """Make a (fused, one-to-many) Detect head return its raw per-level outputs:
    (box_p3, cls_p3, box_p4, cls_p4, box_p5, cls_p5), NCHW; with_features also returns its
    stride-8 and stride-16 inputs (feat_p3, feat_p4) for the distance head (EXP-20)."""
    import types

    def forward(self, x):
        out = []
        for i in range(self.nl):
            out += [self.cv2[i](x[i]), self.cv3[i](x[i])]
        if with_features:
            out += [x[0], x[1]]
        return tuple(out)

    head.forward = types.MethodType(forward, head)
    return head
def export_detector_onnx(pt: Path, onnx_path: Path, hw: tuple[int, int] = GROVE_INPUT_HW,
                         with_features: bool = False) -> dict:
    """Ultralytics .pt → ONNX for the board; returns names, params and output shapes.
    with_features adds the stride-8/16 neck maps as outputs (feature-aware distance head, EXP-20)."""
    import copy

    import onnx
    import onnxslim
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.modules import Detect

    yolo = YOLO(str(pt))
    names = [yolo.names[i] for i in sorted(yolo.names)]
    model = copy.deepcopy(yolo.model).float().eval()
    for p in model.parameters():
        p.requires_grad = False
    head = model.model[-1]
    if hasattr(head, "end2end"):
        head.end2end = False                      # keep the one-to-many head (NMS in firmware); before fuse()
    model = model.fuse(verbose=False)
    for m in model.modules():
        if isinstance(m, Detect):
            m.dynamic, m.export, m.format = False, True, "tflite"
            if getattr(m, "reg_max", 1) != 1:
                raise ValueError("decode_levels assumes reg_max 1 (YOLO26, no DFL)")
            raw_head_forward(m, with_features)
            strides = [int(v) for v in m.stride.tolist()]
    model.eval()
    im = torch.zeros(1, 3, *hw)
    with torch.no_grad():
        y = model(im)
    out_names = [f"{k}_p{int(np.log2(s))}" for s in strides for k in ("box", "cls")]
    if with_features:
        out_names += [f"feat_p{int(np.log2(s))}" for s in strides[:2]]
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, im, str(onnx_path), opset_version=ONNX_OPSET, input_names=["images"],
                      output_names=out_names, dynamo=False)
    slim = onnxslim.slim(onnx.load(str(onnx_path)))
    slim, n_split = split_concat_conv(slim)
    onnx.save(slim, str(onnx_path))
    ops = sorted({n.op_type for n in slim.graph.node})
    return {"names": names, "params": int(sum(p.numel() for p in model.parameters())),
            "head": "raw_levels", "strides": strides, "with_features": with_features, "outputs": {n: list(t.shape) for n, t in zip(out_names, y)},
            "onnx_ops": ops, "concat_conv_rewrites": n_split}


def split_concat_conv(model):
    """Rewrite every channel Concat whose only consumer is a 1×1, group-1 Conv as a sum of Convs:
    Conv(concat(a, b, …)) = Conv_a(a) + Conv_b(b) + … (weights split by input channels, bias once).
    Mathematically identical.  Needed because onnx2tf 2.3.15 garbles the C3k Concat
    (/m/model.6/m.0/Concat: inputs match ONNX to 1e-5, output off by up to 6.5; found 2026-11-12,
    EXP-16).  Returns (model, number of rewrites)."""
    import onnx
    from onnx import helper, numpy_helper, shape_inference

    model = shape_inference.infer_shapes(model)
    g = model.graph
    inits = {t.name: t for t in g.initializer}
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.input)}
    consumers: dict[str, list] = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    graph_outputs = {o.name for o in g.output}

    def attr(n, name, default=None):
        a = next((a for a in n.attribute if a.name == name), None)
        return default if a is None else helper.get_attribute_value(a)

    remove, add, count = set(), [], 0
    for cat in list(g.node):
        if cat.op_type != "Concat" or attr(cat, "axis") not in (1, -3) or cat.output[0] in graph_outputs:
            continue
        cons = consumers.get(cat.output[0], [])
        if len(cons) != 1 or cons[0].op_type != "Conv":
            continue
        conv = cons[0]
        if attr(conv, "group", 1) != 1 or list(attr(conv, "kernel_shape", [1, 1])) != [1, 1] or conv.input[1] not in inits:
            continue
        chans = [shapes.get(i, [0, 0])[1] for i in cat.input]
        if not all(chans):
            continue
        w = numpy_helper.to_array(inits[conv.input[1]])
        b = numpy_helper.to_array(inits[conv.input[2]]) if len(conv.input) > 2 and conv.input[2] in inits else None
        if w.shape[1] != sum(chans):
            continue
        partial, start = [], 0
        for k, (inp, c) in enumerate(zip(cat.input, chans)):
            wn = f"{conv.name}/split{k}_w"
            g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(w[:, start:start + c]), wn))
            ins = [inp, wn]
            if b is not None and k == 0:
                ins.append(conv.input[2])
            out = f"{conv.output[0]}_split{k}"
            add.append(helper.make_node("Conv", ins, [out], name=f"{conv.name}_split{k}", kernel_shape=[1, 1],
                                        strides=attr(conv, "strides", [1, 1]), pads=attr(conv, "pads", [0, 0, 0, 0]),
                                        dilations=attr(conv, "dilations", [1, 1]), group=1))
            partial.append(out)
            start += c
        acc = partial[0]
        for k, nxt in enumerate(partial[1:], 1):
            res = conv.output[0] if k == len(partial) - 1 else f"{conv.output[0]}_acc{k}"
            add.append(helper.make_node("Add", [acc, nxt], [res], name=f"{conv.name}_add{k}"))
            acc = res
        remove.update({id(cat), id(conv)})
        count += 1
    kept = [n for n in g.node if id(n) not in remove]
    # put the new nodes where the removed Conv was (keeps a valid topological order)
    order = []
    pending = {a.output[0]: a for a in add}
    for n in g.node:
        if id(n) in remove and n.op_type == "Conv":
            order += [a for a in add if a.name.startswith(n.name + "_")]
        elif id(n) not in remove:
            order.append(n)
    del g.node[:]
    g.node.extend(order)
    onnx.checker.check_model(model)
    return model, count


def onnx_to_int8_tflite(onnx_path: Path, out_dir: Path, calib: Path, test: Path | None,
                        input_name: str = "images") -> dict[str, Path]:
    """onnx2tf full-integer quantisation; returns the fp32 and full-int8 .tflite paths.
    calib/test: .npy arrays in the model's input layout (NHWC 0–1 for images)."""
    import onnx2tf

    a = np.load(calib)
    zeros = np.zeros((1,) * (a.ndim - 1) + (a.shape[-1],), dtype=np.float32)
    kwargs = dict(input_onnx_file_path=str(onnx_path), output_folder_path=str(out_dir), not_use_onnxsim=True,
                  verbosity="error", output_integer_quantized_tflite=True, quant_type="per-channel",
                  custom_input_op_name_np_data_path=[[input_name, str(calib), zeros, zeros + 1.0]],
                  disable_group_convolution=True, enable_batchmatmul_unfold=True)
    if test is not None:
        kwargs["test_data_nhwc_path"] = str(test)
    elif a.ndim == 4 and a.shape[-1] == 3:
        raise ValueError("image models need a local test array (onnx2tf would download one)")
    onnx2tf.convert(**kwargs)
    stem = onnx_path.stem
    files = {"fp32": out_dir / f"{stem}_float32.tflite", "int8": out_dir / f"{stem}_full_integer_quant.tflite"}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise RuntimeError(f"onnx2tf did not write {missing}")
    return files


def vela_exe() -> Path:
    exe = Path(sys.executable).with_name("vela.exe" if sys.platform == "win32" else "vela")
    if not exe.is_file():
        raise SystemExit(f"vela not found next to {sys.executable}; run with .venv-chip")
    return exe


def run_vela(tflite: Path, out_dir: Path) -> dict:
    """Compile for the Grove V2 NPU; returns the parsed summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(vela_exe()), "--accelerator-config", VELA_ACCELERATOR, "--config", str(HIMAX_VELA_INI),
           "--system-config", VELA_SYSTEM_CONFIG, "--memory-mode", VELA_MEMORY_MODE,
           "--output-dir", str(out_dir), str(tflite)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"vela failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    summary = out_dir / f"{tflite.stem}_summary_{VELA_SYSTEM_CONFIG}.csv"
    s = parse_vela_summary(summary)
    s.update(parse_vela_operators(r.stdout))
    s["vela_tflite"] = str(out_dir / f"{tflite.stem}_vela.tflite")
    s["vela_summary_csv"] = str(summary)
    s["command"] = " ".join(["vela"] + cmd[1:])
    return s


def parse_vela_summary(path: Path) -> dict:
    """The fields of Vela's per-network summary CSV that the chip-fit report uses."""
    with open(path, newline="", encoding="utf-8") as f:
        r = next(csv.DictReader(f))
    r = {k.strip(): v for k, v in r.items()}

    def num(k: str) -> float:
        return float(r[k])

    return {"accelerator": r.get("accelerator_configuration", ""), "sram_kib": num("sram_memory_used"),
            "flash_kib": num("off_chip_flash_memory_used"), "inference_ms": num("inference_time") * 1000.0,
            "fps": num("inferences_per_second"), "cycles_total": num("cycles_total"),
            "cycles_flash": num("cycles_off_chip_flash_access"), "macs": num("nn_macs"),
            "weights_original_bytes": num("total_original_weights"),
            "weights_npu_encoded_bytes": num("total_npu_encoded_weights")}


def parse_vela_operators(stdout: str) -> dict:
    """NPU / CPU operator counts from Vela's console summary ("CPU operators = 0 (0.0%)")."""
    import re

    out = {}
    for key in ("NPU", "CPU"):
        m = re.search(rf"{key} operators\s*=\s*(\d+)", stdout)
        out[f"{key.lower()}_ops"] = int(m.group(1)) if m else None
    return out

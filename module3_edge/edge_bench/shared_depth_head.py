# edge_bench/shared_depth_head.py
# ─────────────────────────────────────────────────────────────
# Module 3 – P5 Shared-Backbone Dense Depth Decoder on frozen r4a
# (GPU_FUTURE_WORK.md P5).
#
# Attaches a tiny Ethos-U55-friendly multi-scale dense depth decoder onto
# r4a's frozen stride-8 (feat_p3, 64x32x40) and stride-16 (feat_p4,
# 128x16x20) neck maps, distilling from NYU-Edge train boxes + Depth
# Anything V2 Small pseudo-depth maps (train split only, 0 test leakage).
#
# Two subcommands:
#   train   (.venv, CUDA/CPU): extract r4a neck maps, train decoder, score
#           PyTorch fp32, and write model.pt + head.onnx + calib_{p3,p4}.npy
#   export  (.venv-chip): convert head.onnx -> TFLite fp32/int8 + Vela,
#           score true e2e int8 (exported r4a int8 neck -> int8 depth head),
#           and compile the unified joint r4a+depth graph with Vela 5.2.0.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_bench.depth_baselines import (  # noqa: E402
    _box_cells,
    _set_online_mode,
    letterbox_depth,
    predict_hf_depth_maps,
    score_depth_maps,
)
from edge_config.config import MODULE_ROOT, NYU_EDGE_DIR, OWNCHECK_DIR, PROJECT_ROOT, SIZE_TABLE_PATH  # noqa: E402
from edge_distance import rows as R  # noqa: E402
from edge_distance.features import SizeTable  # noqa: E402
from edge_export.export_models import OUT_ROOT, build_image_calibration, calibration_images, file_info  # noqa: E402
from edge_export.grove import (  # noqa: E402
    GROVE_INPUT_HW,
    ONNX_OPSET,
    dequantize,
    letterbox,
    onnx_to_int8_tflite,
    quantize,
    resolve_manifest_path,
    run_vela,
    split_concat_conv,
)
from edge_export.vela_upydnet import unletterbox_depth_map  # noqa: E402

DEFAULT_R4A = MODULE_ROOT / "edge_training" / "runs" / "r4a_yolo26n_ft49_320" / "weights" / "best.pt"
DEFAULT_TEACHER = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
RUNS_DIR = MODULE_ROOT / "edge_bench" / "runs"
REPORT_DIR = PROJECT_ROOT / "research" / "experiments" / "2026-12-12_p5_shared_depth"


def build_shared_depth_head(c_p3: int = 64, c_p4: int = 128):
    """Tiny Ethos-U55-friendly dense depth decoder over r4a's (feat_p3, feat_p4) -> (B, 1, 128, 160)."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    def conv_bn_relu(ci: int, co: int, k: int = 3) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(ci, co, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(co),
            nn.ReLU(inplace=True),
        )

    class SharedNeckDepthHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.p4_proj = conv_bn_relu(c_p4, 32, k=1)
            self.p3_proj = conv_bn_relu(c_p3, 32, k=1)
            self.fuse3 = nn.Sequential(conv_bn_relu(64, 32, k=3), conv_bn_relu(32, 32, k=3))
            self.dec2 = conv_bn_relu(32, 24, k=3)
            self.head = nn.Sequential(conv_bn_relu(24, 16, k=3), nn.Conv2d(16, 1, 3, padding=1))
            nn.init.constant_(self.head[-1].bias, float(np.log(2.0)))

        def forward(self, feat_p3: torch.Tensor, feat_p4: torch.Tensor) -> torch.Tensor:
            u4 = F.interpolate(self.p4_proj(feat_p4), scale_factor=2.0, mode="bilinear", align_corners=False)
            x3 = self.fuse3(torch.cat([self.p3_proj(feat_p3), u4], dim=1))
            x2 = self.dec2(F.interpolate(x3, scale_factor=2.0, mode="bilinear", align_corners=False))
            x1 = F.interpolate(x2, scale_factor=2.0, mode="bilinear", align_corners=False)
            log_depth = self.head(x1).clamp(-1.6, 2.5)
            return torch.exp(log_depth)

    return SharedNeckDepthHead()


def _eval_sets(sizes: SizeTable, detect_csv: Path | None) -> tuple[list[tuple[str, dict, list[str], np.ndarray | None]], dict[str, Path]]:
    nyu_49 = R.nyu_outline_49_rows(sizes)
    test_49 = R.subset(nyu_49, nyu_49["split"] == "test")
    own = R.owncheck_rows(sizes)
    own_no30 = R.subset(own, own["distance"] > 0.31)
    own_fr = R.owncheck_rows(sizes, all_frames=True)
    with open(OWNCHECK_DIR / "v1" / "placements_v1.csv", newline="", encoding="utf-8") as f:
        pl_img = {r["placement_id"]: OWNCHECK_DIR / r["frame1_path"] for r in csv.DictReader(f)}

    sets: list[tuple[str, dict, list[str], np.ndarray | None]] = [
        ("nyu_test_49_edge49", test_49, [f"nyu:{str(k).split(':', 1)[0]}" for k in test_49["key"]],
         np.array([str(k).split(":")[0] for k in test_49["key"]])),
        ("owncheck", own, [f"own:{k}" for k in own["key"]], None),
        ("owncheck_without_0.30", own_no30, [f"own:{k}" for k in own_no30["key"]], None),
        ("owncheck_frames", own_fr, [f"ownfr:{k}" for k in own_fr["key"]],
         np.array([str(k).split("/")[1] for k in own_fr["key"]])),
    ]
    if detect_csv is not None:
        det_rows, _ = R.nyu_detector_rows(sizes, detect_csv)
        sets.insert(1, ("nyu_test_r4a_det", det_rows, [f"nyu:{str(k).split(':', 1)[0]}" for k in det_rows["key"]],
                        np.array([str(k).split(":")[0] for k in det_rows["key"]])))

    unique_imgs: dict[str, Path] = {}
    for _, _, ikeys, _ in sets:
        for ik in ikeys:
            if ik not in unique_imgs:
                kind, val = ik.split(":", 1)
                if kind == "nyu":
                    unique_imgs[ik] = NYU_EDGE_DIR / "images" / f"{int(val):04d}.png"
                elif kind == "own":
                    unique_imgs[ik] = pl_img[val]
                else:
                    unique_imgs[ik] = OWNCHECK_DIR / val
    return sets, unique_imgs


def _extract_pt_neck_maps(weights: Path, image_paths: dict[str, Path], device: str) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], list[int]]:
    """Run frozen r4a PyTorch model once per unique image and return (feat_p3, feat_p4) NCHW float32 arrays."""
    import cv2
    import torch
    from edge_distance.detector_features import DetectorFeatures

    fx = DetectorFeatures(weights, hw=GROVE_INPUT_HW, device=device)
    feats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with torch.no_grad():
        for idx, (key, path) in enumerate(image_paths.items(), 1):
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise SystemExit(f"cannot read {path}")
            x = letterbox(bgr, GROVE_INPUT_HW)
            t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(device)
            fx.model(t)
            feats[key] = (fx._out[0][0].float().cpu().numpy(), fx._out[1][0].float().cpu().numpy())
            if idx % 300 == 0:
                print(f"  r4a neck extract: {idx}/{len(image_paths)}", flush=True)
    return feats, fx.channels


def _load_or_build_teacher(nyu_all: dict, teacher_id: str, cache_path: Path, device: str, local_only: bool) -> dict[str, np.ndarray]:
    if cache_path.is_file():
        z = np.load(cache_path, allow_pickle=False)
        print(f"loaded cached teacher maps ({len(z.files)} images) from {cache_path}", flush=True)
        return {k: z[k] for k in z.files}
    tr_ids = sorted({str(k).split(":", 1)[0] for k in R.subset(nyu_all, nyu_all["split"] == "train")["key"]})
    tr_paths = {i: NYU_EDGE_DIR / "images" / f"{int(i):04d}.png" for i in tr_ids}
    print(f"=== Caching {teacher_id} pseudo-depth on {len(tr_paths)} NYU TRAIN images ({device}) ===", flush=True)
    maps, _ = predict_hf_depth_maps(teacher_id, tr_paths, device, local_only=local_only)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **{k: v.astype(np.float16) for k, v in maps.items()})
    return {k: v.astype(np.float32) for k, v in maps.items()}


def _train_shared_head(nyu_all: dict, neck_feats: dict[str, tuple[np.ndarray, np.ndarray]], channels: list[int],
                       teacher_train_maps: dict[str, np.ndarray] | None, device: str,
                       epochs: int = 60, batch_size: int = 32, lr: float = 1e-3, seed: int = 0):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_shared_depth_head(channels[0], channels[1]).to(device)
    out_hw = (GROVE_INPUT_HW[0] // 2, GROVE_INPUT_HW[1] // 2)

    def build_split(split_name: str):
        sub = R.subset(nyu_all, nyu_all["split"] == split_name)
        by_img: dict[str, dict] = {}
        for i in range(len(sub["key"])):
            img_id = str(sub["key"][i]).split(":", 1)[0]
            rec = by_img.setdefault(img_id, {"boxes": [], "dists": []})
            rec["boxes"].append(sub["box"][i])
            rec["dists"].append(float(sub["distance"][i]))
        items = []
        for img_id, rec in sorted(by_img.items()):
            p3, p4 = neck_feats[f"nyu:{img_id}"]
            # NYU-Edge images are all 480x640 (verified in depth_baselines.py)
            cells = [_box_cells(np.asarray(b), (480, 640), out_hw) for b in rec["boxes"]]
            t_map = None
            if teacher_train_maps and img_id in teacher_train_maps:
                t_lb = letterbox_depth(teacher_train_maps[img_id].astype(np.float32), GROVE_INPUT_HW)
                t_map = F.interpolate(torch.as_tensor(t_lb)[None, None], size=out_hw, mode="bilinear", align_corners=False)[0, 0].numpy()
            items.append((p3, p4, cells, np.log(np.asarray(rec["dists"], np.float32)), t_map))
        return items

    tr_items = build_split("train")
    va_items = build_split("val")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val, best_state, hist = float("inf"), None, []

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_items))
        tr_loss = 0.0
        for s in range(0, len(order), batch_size):
            bidx = order[s : s + batch_size]
            p3s = torch.as_tensor(np.stack([tr_items[i][0] for i in bidx]), device=device)
            p4s = torch.as_tensor(np.stack([tr_items[i][1] for i in bidx]), device=device)
            preds = model(p3s, p4s)[:, 0]
            loss = p3s.new_tensor(0.0)
            n_boxes = 0
            for b_i, idx in enumerate(bidx):
                pmap = preds[b_i]
                for (y1, y2, x1, x2), log_t in zip(tr_items[idx][2], tr_items[idx][3]):
                    loss = loss + torch.abs(torch.log(pmap[y1:y2, x1:x2].mean() + 1e-4) - float(log_t))
                    n_boxes += 1
            loss = loss / max(1, n_boxes)
            if teacher_train_maps is not None:
                t_batch = torch.as_tensor(np.stack([tr_items[i][4] for i in bidx]), device=device)
                mask = t_batch > 0.05
                if mask.any():
                    loss = loss + 0.5 * torch.abs(torch.log(preds[mask] + 1e-4) - torch.log(t_batch[mask] + 1e-4)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += float(loss.detach()) * len(bidx)
        sched.step()

        model.eval()
        va_errs = []
        with torch.no_grad():
            for s in range(0, len(va_items), batch_size):
                chunk = va_items[s : s + batch_size]
                p3s = torch.as_tensor(np.stack([c[0] for c in chunk]), device=device)
                p4s = torch.as_tensor(np.stack([c[1] for c in chunk]), device=device)
                preds = model(p3s, p4s)[:, 0].cpu().numpy()
                for b_i, item in enumerate(chunk):
                    pmap = preds[b_i]
                    for (y1, y2, x1, x2), log_t in zip(item[2], item[3]):
                        va_errs.append(abs(float(np.median(pmap[y1:y2, x1:x2])) - float(np.exp(log_t))))
        va_mae = float(np.mean(va_errs))
        hist.append({"epoch": ep, "train_loss": tr_loss / len(tr_items), "val_mae_m": va_mae})
        if va_mae < best_val:
            best_val = va_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"  SharedDepth ep {ep:2d}/{epochs}  train_loss {tr_loss / len(tr_items):.4f}  val_mae {va_mae:.4f} m", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def export_head_onnx(head, c_p3: int, c_p4: int, onnx_path: Path) -> None:
    import torch

    h3, w3 = GROVE_INPUT_HW[0] // 8, GROVE_INPUT_HW[1] // 8
    h4, w4 = GROVE_INPUT_HW[0] // 16, GROVE_INPUT_HW[1] // 16
    head_cpu = head.cpu().eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        head_cpu,
        (torch.zeros(1, c_p3, h3, w3), torch.zeros(1, c_p4, h4, w4)),
        str(onnx_path),
        opset_version=ONNX_OPSET,
        input_names=["feat_p3", "feat_p4"],
        output_names=["depth"],
        dynamo=False,
    )


def export_joint_r4a_depth_onnx(r4a_weights: Path, head, onnx_path: Path) -> dict:
    """Attach trained SharedNeckDepthHead onto frozen r4a Detect neck and export unified ONNX."""
    import copy
    import types
    import onnx
    import onnxslim
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.modules import Detect

    yolo = YOLO(str(r4a_weights))
    model = copy.deepcopy(yolo.model).float().eval()
    for p in model.parameters():
        p.requires_grad = False
    head_det = model.model[-1]
    if hasattr(head_det, "end2end"):
        head_det.end2end = False
    model = model.fuse(verbose=False)
    depth_mod = copy.deepcopy(head).float().eval()
    for p in depth_mod.parameters():
        p.requires_grad = False

    for m in model.modules():
        if isinstance(m, Detect):
            m.dynamic, m.export, m.format = False, True, "tflite"
            m.p5_depth_head = depth_mod

            def _joint_forward(self, x):
                out = []
                for i in range(self.nl):
                    out += [self.cv2[i](x[i]), self.cv3[i](x[i])]
                out.append(self.p5_depth_head(x[0], x[1]))
                return tuple(out)

            m.forward = types.MethodType(_joint_forward, m)
            strides = [int(v) for v in m.stride.tolist()]
    model.eval()
    im = torch.zeros(1, 3, *GROVE_INPUT_HW)
    with torch.no_grad():
        y = model(im)
    out_names = [f"{k}_p{int(np.log2(s))}" for s in strides for k in ("box", "cls")] + ["depth"]
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, im, str(onnx_path), opset_version=ONNX_OPSET,
                      input_names=["images"], output_names=out_names, dynamo=False)
    slim = onnxslim.slim(onnx.load(str(onnx_path)))
    slim, n_split = split_concat_conv(slim)
    onnx.save(slim, str(onnx_path))
    return {"params": int(sum(p.numel() for p in model.parameters())), "outputs": {n: list(t.shape) for n, t in zip(out_names, y)},
            "concat_conv_rewrites": n_split}


def onnx_to_int8_tflite_multi(onnx_path: Path, out_dir: Path, calibs: list[tuple[str, Path]]) -> dict[str, Path]:
    """2-input NHWC calibration wrapper around onnx2tf for standalone SharedNeckDepthHead."""
    import onnx2tf

    custom = []
    for name, cpath in calibs:
        a = np.load(cpath)
        zeros = np.zeros((1,) * (a.ndim - 1) + (a.shape[-1],), dtype=np.float32)
        custom.append([name, str(cpath), zeros, zeros + 1.0])
    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(out_dir),
        not_use_onnxsim=True,
        verbosity="error",
        output_integer_quantized_tflite=True,
        quant_type="per-channel",
        custom_input_op_name_np_data_path=custom,
        disable_group_convolution=True,
        enable_batchmatmul_unfold=True,
    )
    stem = onnx_path.stem
    files = {"fp32": out_dir / f"{stem}_float32.tflite", "int8": out_dir / f"{stem}_full_integer_quant.tflite"}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise RuntimeError(f"onnx2tf did not write {missing}")
    return files


def _write_markdown(path: Path, title: str, rows_data: dict[str, dict], notes: list[str]) -> None:
    lines = [title, "", *notes, "",
             "| Variant | Set | Pooling | n | MAE (m) [95% CI] | AbsRel | δ<1.25 | Reach P/R/F1 | Infer ms |",
             "|---|---|---|---:|---|---|---|---|---:|"]
    for vname, entry in rows_data.items():
        lat = entry.get("median_inference_ms", entry.get("cpu_median_ms", 0.0))
        for sname, pools in entry["sets"].items():
            for pname, r in pools.items():
                ci = r["ci95"]
                rp, rr, rf = (f"{r[k]:.3f}" if r.get(k) is not None else "—"
                              for k in ("reach_precision", "reach_recall", "reach_f1"))
                lines.append(f"| {vname} | {sname} | {pname} | {r['n']} | {r['mae_m']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | "
                             f"{r['absrel']:.3f} | {r['delta_1_25']:.3f} | {rp}/{rr}/{rf} | {lat:.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_train(args) -> int:
    import cv2
    import torch
    import torch.nn.functional as F

    _set_online_mode(args.download)
    sizes = SizeTable.load(SIZE_TABLE_PATH)
    nyu_all = R.nyu_outline_rows(sizes)
    sets, unique_test = _eval_sets(sizes, args.detect_csv)

    # Include NYU train & val images for frozen neck extraction + 200-image calibration
    calib_ids = calibration_images()
    train_val_ids = sorted({str(k).split(":", 1)[0] for k in R.subset(nyu_all, nyu_all["split"] != "test")["key"]} | set(calib_ids))
    all_imgs = dict(unique_test)
    for img_id in train_val_ids:
        all_imgs.setdefault(f"nyu:{img_id}", NYU_EDGE_DIR / "images" / f"{int(img_id):04d}.png")

    print(f"=== Extracting frozen r4a neck maps for {len(all_imgs)} images ({args.device}) ===", flush=True)
    neck_feats, channels = _extract_pt_neck_maps(args.r4a, all_imgs, args.device)

    teacher_maps = None
    if not args.no_teacher:
        cache_p = RUNS_DIR / "p5_teacher_nyu_train_dav2_small.npz"
        teacher_maps = _load_or_build_teacher(nyu_all, args.teacher, cache_p, args.device, local_only=not args.download)

    print(f"=== Training SharedNeckDepthHead ({channels[0]}+{channels[1]} -> 128x160, {args.epochs} ep) ===", flush=True)
    head, hist = _train_shared_head(nyu_all, neck_feats, channels, teacher_maps, args.device,
                                    epochs=args.epochs, batch_size=args.batch, lr=args.lr, seed=args.seed)

    maps_pt, times_pt = {}, []
    with torch.no_grad():
        for key, path in unique_test.items():
            bgr = cv2.imread(str(path))
            p3, p4 = neck_feats[key]
            t_p3 = torch.as_tensor(p3[None], device=args.device)
            t_p4 = torch.as_tensor(p4[None], device=args.device)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = head(t_p3, t_p4)[0, 0]
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            times_pt.append((time.perf_counter() - t0) * 1000.0)
            h0, w0 = bgr.shape[:2]
            r = min(GROVE_INPUT_HW[0] / h0, GROVE_INPUT_HW[1] / w0)
            nh, nw = int(round(h0 * r)), int(round(w0 * r))
            top, left = int(round((GROVE_INPUT_HW[0] - nh) / 2 - 0.1)), int(round((GROVE_INPUT_HW[1] - nw) / 2 - 0.1))
            full_lb = F.interpolate(pred[None, None], size=GROVE_INPUT_HW, mode="bilinear", align_corners=False)[0, 0]
            orig = F.interpolate(full_lb[top : top + nh, left : left + nw][None, None], size=(h0, w0), mode="bilinear", align_corners=False)[0, 0]
            maps_pt[key] = orig.float().cpu().numpy()

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = RUNS_DIR / f"p5_shared_depth_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.save({"state_dict": head.cpu().state_dict(), "channels": channels, "r4a": str(args.r4a)}, run_dir / "model.pt")
    export_head_onnx(head, channels[0], channels[1], run_dir / "head.onnx")
    # Save NHWC calibration arrays for onnx2tf (matching the 200 NYU train images)
    np.save(run_dir / "calib_p3.npy", np.stack([neck_feats[f"nyu:{i}"][0].transpose(1, 2, 0) for i in calib_ids]).astype(np.float32))
    np.save(run_dir / "calib_p4.npy", np.stack([neck_feats[f"nyu:{i}"][1].transpose(1, 2, 0) for i in calib_ids]).astype(np.float32))

    entry = {"params": int(sum(p.numel() for p in head.parameters())), "median_inference_ms": float(np.median(times_pt)),
             "distilled": teacher_maps is not None, "history": hist, "sets": {}}
    for sname, rows, ikeys, clusters in sets:
        entry["sets"][sname] = {
            "full_box_median": score_depth_maps(rows, ikeys, maps_pt, clusters, crop_frac=1.0),
            "center50_median": score_depth_maps(rows, ikeys, maps_pt, clusters, crop_frac=0.5),
        }
        print(f"  P5 PyTorch {sname}: full={entry['sets'][sname]['full_box_median']['mae_m']:.3f}m, "
              f"c50={entry['sets'][sname]['center50_median']['mae_m']:.3f}m", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {"script": "module3_edge/edge_bench/shared_depth_head.py", "mode": "train",
               "date": dt.datetime.now().isoformat(timespec="seconds"), "run_dir": str(run_dir),
               "r4a": str(args.r4a), "results": {"SharedNeckDepth_pytorch_fp32": entry}}
    (args.out / f"p5_train_{stamp}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_markdown(args.out / f"p5_train_{stamp}.md", f"# P5 Shared-Backbone Dense Depth ({stamp})",
                    payload["results"], [f"- Run: `{run_dir}` | Params: `{entry['params']:,}` | Distilled: `{entry['distilled']}`"])
    print(f"wrote {run_dir}\nwrote {args.out / f'p5_train_{stamp}.md'}")
    return 0


def _latest_p5_run() -> Path:
    runs = sorted(RUNS_DIR.glob("p5_shared_depth_*"))
    if not runs:
        raise SystemExit("no p5_shared_depth_* run found under module3_edge/edge_bench/runs; pass --run-dir")
    return runs[-1]


def cmd_export(args) -> int:
    import cv2
    import torch
    from ai_edge_litert.interpreter import Interpreter

    run_dir = args.run_dir or _latest_p5_run()
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    channels = ckpt["channels"]
    head = build_shared_depth_head(channels[0], channels[1]).eval()
    head.load_state_dict(ckpt["state_dict"])

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = args.out or OUT_ROOT / f"p5_shared_depth_{stamp}"
    if out.exists() and any(out.iterdir()):
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    local_onnx = out / "head.onnx"
    shutil.copy2(run_dir / "head.onnx", local_onnx)
    head_files = onnx_to_int8_tflite_multi(local_onnx, out / "head_tf",
                                           [("feat_p3", run_dir / "calib_p3.npy"), ("feat_p4", run_dir / "calib_p4.npy")])
    head_vela = run_vela(head_files["int8"], out / "head_vela")
    print(f"Vela SharedNeckDepthHead int8: {head_vela['inference_ms']:.2f} ms, SRAM {head_vela['sram_kib']:.1f} KiB, "
          f"flash {head_vela['flash_kib']:.1f} KiB, NPU ops {head_vela['npu_ops']}, CPU ops {head_vela['cpu_ops']}", flush=True)

    joint_vela = None
    if not args.skip_joint_vela:
        calib_p, test_p = build_image_calibration(calibration_images(), out)
        joint_onnx = out / "r4a_joint_depth.onnx"
        export_joint_r4a_depth_onnx(args.r4a, head, joint_onnx)
        joint_files = onnx_to_int8_tflite(joint_onnx, out / "joint_tf", calib_p, test_p, input_name="images")
        joint_vela = run_vela(joint_files["int8"], out / "joint_vela")
        print(f"Vela JOINT r4a+SharedDepth int8: {joint_vela['inference_ms']:.2f} ms, SRAM {joint_vela['sram_kib']:.1f} KiB, "
              f"flash {joint_vela['flash_kib']:.1f} KiB, NPU ops {joint_vela['npu_ops']}, CPU ops {joint_vela['cpu_ops']}", flush=True)

    # Evaluate end-to-end exported detector neck -> exported SharedNeckDepthHead TFLite
    man = json.loads((args.detector_export_dir / "manifest.json").read_text(encoding="utf-8"))
    dm = man["models"][args.detector_model]
    sizes = SizeTable.load(SIZE_TABLE_PATH)
    sets, unique_imgs = _eval_sets(sizes, args.detect_csv)
    results: dict = {}

    for variant in ("tflite_fp32", "tflite_int8"):
        det_path = resolve_manifest_path(MODULE_ROOT, dm["files"][variant]["path"])
        det_it = Interpreter(model_path=str(det_path), num_threads=args.threads)
        det_it.allocate_tensors()
        det_inp = det_it.get_input_details()[0]
        det_outs = det_it.get_output_details()
        # Locate feat_p3 (32x40x64 NHWC) and feat_p4 (16x20x128 NHWC) by spatial shape
        p3_det = next(o for o in det_outs if tuple(o["shape"][1:3]) == (32, 40) and int(o["shape"][3]) == channels[0])
        p4_det = next(o for o in det_outs if tuple(o["shape"][1:3]) == (16, 20) and int(o["shape"][3]) == channels[1])

        head_it = Interpreter(model_path=str(head_files["fp32" if variant == "tflite_fp32" else "int8"]), num_threads=args.threads)
        head_it.allocate_tensors()
        head_inps = {tuple(d["shape"][1:]): d for d in head_it.get_input_details()}
        p3_hin = head_inps[(32, 40, channels[0])]
        p4_hin = head_inps[(16, 20, channels[1])]
        head_out = head_it.get_output_details()[0]

        maps, times = {}, []
        for idx, (key, path) in enumerate(unique_imgs.items(), 1):
            bgr = cv2.imread(str(path))
            x = letterbox(bgr, GROVE_INPUT_HW)[None]
            if det_inp["dtype"] in (np.int8, np.uint8):
                x = quantize(x, *det_inp["quantization"], det_inp["dtype"])
            t0 = time.perf_counter()
            det_it.set_tensor(det_inp["index"], x)
            det_it.invoke()
            f3 = det_it.get_tensor(p3_det["index"])
            f4 = det_it.get_tensor(p4_det["index"])
            if p3_det["dtype"] in (np.int8, np.uint8):
                f3 = dequantize(f3, *p3_det["quantization"])
            if p4_det["dtype"] in (np.int8, np.uint8):
                f4 = dequantize(f4, *p4_det["quantization"])

            h_in3 = quantize(f3, *p3_hin["quantization"], p3_hin["dtype"]) if p3_hin["dtype"] in (np.int8, np.uint8) else f3.astype(p3_hin["dtype"])
            h_in4 = quantize(f4, *p4_hin["quantization"], p4_hin["dtype"]) if p4_hin["dtype"] in (np.int8, np.uint8) else f4.astype(p4_hin["dtype"])
            head_it.set_tensor(p3_hin["index"], h_in3)
            head_it.set_tensor(p4_hin["index"], h_in4)
            head_it.invoke()
            y = head_it.get_tensor(head_out["index"])
            if head_out["dtype"] in (np.int8, np.uint8):
                y = dequantize(y, *head_out["quantization"])
            maps[key] = unletterbox_depth_map(y, bgr.shape[:2], GROVE_INPUT_HW)
            times.append((time.perf_counter() - t0) * 1000.0)
            if idx % 300 == 0:
                print(f"  e2e {variant}: {idx}/{len(unique_imgs)}", flush=True)

        entry = {"cpu_median_ms": float(np.median(times)), "sets": {}}
        for sname, rows, ikeys, clusters in sets:
            entry["sets"][sname] = {
                "full_box_median": score_depth_maps(rows, ikeys, maps, clusters, crop_frac=1.0),
                "center50_median": score_depth_maps(rows, ikeys, maps, clusters, crop_frac=0.5),
            }
        results[f"SharedNeckDepth_{variant}"] = entry

    args.report_out.mkdir(parents=True, exist_ok=True)
    payload = {
        "script": "module3_edge/edge_bench/shared_depth_head.py",
        "mode": "export",
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "detector_export_dir": str(args.detector_export_dir),
        "head_vela": {k: v for k, v in head_vela.items() if k != "vela_tflite"},
        "joint_vela": ({k: v for k, v in joint_vela.items() if k != "vela_tflite"} if joint_vela else None),
        "head_int8_bytes": head_files["int8"].stat().st_size,
        "files": {"head_onnx": file_info(local_onnx), "head_fp32": file_info(head_files["fp32"]),
                  "head_int8": file_info(head_files["int8"]), "head_vela": file_info(Path(head_vela["vela_tflite"]))},
        "results": results,
    }
    out_json = args.report_out / f"p5_vela_{stamp}.json"
    out_md = args.report_out / f"p5_vela_{stamp}.md"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    notes = [
        f"- **Head-only Vela (`int8`)**: `{head_vela['inference_ms']:.2f} ms` | SRAM `{head_vela['sram_kib']:.1f} KiB` | "
        f"Flash `{head_vela['flash_kib']:.1f} KiB` | NPU ops `{head_vela['npu_ops']}` | CPU ops `{head_vela['cpu_ops']}` | "
        f"int8 weights `{head_files['int8'].stat().st_size / 1024:.1f} KiB`",
    ]
    if joint_vela:
        notes.append(
            f"- **Joint `r4a + SharedDepth` Vela (`int8`)**: `{joint_vela['inference_ms']:.2f} ms` | SRAM `{joint_vela['sram_kib']:.1f} KiB` | "
            f"Flash `{joint_vela['flash_kib']:.1f} KiB` | NPU ops `{joint_vela['npu_ops']}` | CPU ops `{joint_vela['cpu_ops']}`"
        )
    _write_markdown(out_md, f"# P5 Shared-Backbone Dense Depth TFLite & Vela ({stamp})", results, notes)
    print(f"wrote {out_json}\nwrote {out_md}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="P5 Shared-Backbone Dense Depth Decoder on frozen r4a.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="Extract frozen r4a neck maps, train decoder, score PyTorch fp32.")
    tr.add_argument("--r4a", type=Path, default=DEFAULT_R4A)
    tr.add_argument("--teacher", default=DEFAULT_TEACHER)
    tr.add_argument("--no-teacher", action="store_true")
    tr.add_argument("--download", action="store_true")
    tr.add_argument("--detect-csv", type=Path, default=None)
    tr.add_argument("--epochs", type=int, default=60)
    tr.add_argument("--batch", type=int, default=32)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    tr.add_argument("--out", type=Path, default=REPORT_DIR)

    ex = sub.add_parser("export", help="Convert to TFLite fp32/int8, compile Vela, and score e2e int8 (.venv-chip).")
    ex.add_argument("--run-dir", type=Path, default=None)
    ex.add_argument("--r4a", type=Path, default=DEFAULT_R4A)
    ex.add_argument("--detector-export-dir", type=Path, required=True)
    ex.add_argument("--detector-model", default="r4a")
    ex.add_argument("--detect-csv", type=Path, default=None)
    ex.add_argument("--skip-joint-vela", action="store_true")
    ex.add_argument("--out", type=Path, default=None)
    ex.add_argument("--report-out", type=Path, default=REPORT_DIR)
    ex.add_argument("--threads", type=int, default=4)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return cmd_train(args) if args.cmd == "train" else cmd_export(args)


if __name__ == "__main__":
    raise SystemExit(main())

# edge_bench/depth_baselines.py
# ─────────────────────────────────────────────────────────────
# Module 3 – Task 3 monocular depth baselines (C3):
#   1. Zero-shot metric depth via Hugging Face Transformers
#      (Depth-Anything-V2-Metric-Indoor-Small/Base, ZoeDepth, etc.)
#   2. Lightweight MCU pyramidal CNN (MicroPyDNet, ~145K params,
#      Ethos-U55 exportable following Peluso et al. 2020) trained on
#      NYU-Edge v1 train split (box-median or train-only distilled).
#
# Evaluates masked-box depth pooling (full box median & central-50%
# crop median) with 95% clustered bootstrap CIs on:
#   - nyu_test_49_edge49 (n=2,740, "edge49" priors)
#   - nyu_test_r4a_det   (matched r4a boxes, e.g. 256x320 int8 n=881)
#   - owncheck (n=28), owncheck_without_0.30 (n=24), owncheck_frames (n=558)
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python -B edge_bench\depth_baselines.py --download --out ..\research\reproduction_check\depth_baselines
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import NYU_EDGE_DIR, OWNCHECK_DIR, PROJECT_ROOT, SIZE_TABLE_PATH  # noqa: E402
from edge_distance import rows as R  # noqa: E402
from edge_distance.features import SizeTable  # noqa: E402
from edge_distance.metrics import distance_metrics  # noqa: E402
from edge_distance.rigor_checks import bootstrap_mae_ci  # noqa: E402
from edge_export.grove import GROVE_INPUT_HW, letterbox  # noqa: E402

OUT_DIR = PROJECT_ROOT / "research" / "experiments" / "2026-12-11_depth_baselines"
DEFAULT_HF_MODELS = (
    "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
)


def pool_depth_box(depth_map: np.ndarray, box_xyxy: np.ndarray, crop_frac: float = 1.0) -> float:
    """Median predicted metric depth (m) inside a box; optional central crop_frac (e.g. 0.5)."""
    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    if crop_frac < 1.0:
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        hw, hh = 0.5 * (x2 - x1) * crop_frac, 0.5 * (y2 - y1) * crop_frac
        x1, x2, y1, y2 = cx - hw, cx + hw, cy - hh, cy + hh
    ix1, ix2 = max(0, int(np.floor(x1))), min(w, int(np.ceil(x2)))
    iy1, iy2 = max(0, int(np.floor(y1))), min(h, int(np.ceil(y2)))
    if ix2 <= ix1:
        ix1 = min(max(0, int(round(0.5 * (x1 + x2)))), w - 1)
        ix2 = ix1 + 1
    if iy2 <= iy1:
        iy1 = min(max(0, int(round(0.5 * (y1 + y2)))), h - 1)
        iy2 = iy1 + 1
    patch = depth_map[iy1:iy2, ix1:ix2]
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if len(valid) == 0:
        return float(np.nanmedian(depth_map))
    return float(np.median(valid))


def _set_online_mode(download: bool) -> None:
    if not download:
        return
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(key, None)


def predict_hf_depth_maps(model_id: str, image_paths: dict[str, Path], device: str, local_only: bool) -> tuple[dict[str, np.ndarray], float]:
    """Run Hugging Face AutoModelForDepthEstimation once per unique image and return resized (H, W) metre maps."""
    import cv2
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=local_only)
    model = AutoModelForDepthEstimation.from_pretrained(model_id, local_files_only=local_only).to(device).eval()
    maps: dict[str, np.ndarray] = {}
    times: list[float] = []
    with torch.no_grad():
        for idx, (key, path) in enumerate(image_paths.items(), 1):
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise SystemExit(f"cannot read {path}")
            rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            inputs = processor(images=rgb, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = model(**inputs).predicted_depth
            up = F.interpolate(pred.unsqueeze(1), size=bgr.shape[:2], mode="bilinear", align_corners=False)[0, 0]
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
            maps[key] = up.float().cpu().numpy()
            if idx % 200 == 0:
                print(f"  {model_id.split('/')[-1]}: {idx}/{len(image_paths)} images", flush=True)
    return maps, float(np.median(times)) if times else 0.0


def build_micro_pydnet():
    """Lightweight Ethos-U55-friendly 4-scale pyramidal depth CNN (~145K params, 256x320 -> 128x160 metric depth)."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    def conv_block(ci: int, co: int, stride: int = 1) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(ci, co, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(co),
            nn.LeakyReLU(0.1, inplace=True),
        )

    class MicroPyDNet(nn.Module):
        def __init__(self):
            super().__init__()
            # Encoder (strides 2, 4, 8, 16)
            self.e1 = nn.Sequential(conv_block(3, 16, 2), conv_block(16, 16, 1))
            self.e2 = nn.Sequential(conv_block(16, 32, 2), conv_block(32, 32, 1))
            self.e3 = nn.Sequential(conv_block(32, 48, 2), conv_block(48, 48, 1))
            self.e4 = nn.Sequential(conv_block(48, 64, 2), conv_block(64, 64, 1))
            # Pyramidal decoder (1/16 -> 1/8 -> 1/4 -> 1/2)
            self.d4 = nn.Sequential(conv_block(64, 32), nn.Conv2d(32, 1, 3, padding=1))
            self.d3 = nn.Sequential(conv_block(48 + 1 + 32, 32), nn.Conv2d(32, 1, 3, padding=1))
            self.p3 = conv_block(48 + 1 + 32, 32)
            self.d2 = nn.Sequential(conv_block(32 + 1 + 32, 24), nn.Conv2d(24, 1, 3, padding=1))
            self.p2 = conv_block(32 + 1 + 32, 24)
            self.d1 = nn.Sequential(conv_block(16 + 1 + 24, 16), nn.Conv2d(16, 1, 3, padding=1))
            # Log-depth initialization around ~2.0 m
            nn.init.constant_(self.d1[-1].bias, float(np.log(2.0)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            f1 = self.e1(x)
            f2 = self.e2(f1)
            f3 = self.e3(f2)
            f4 = self.e4(f3)

            u4 = F.interpolate(f4, size=f3.shape[2:], mode="bilinear", align_corners=False)
            p4_up = F.interpolate(self.d4(f4), size=f3.shape[2:], mode="bilinear", align_corners=False)
            c3 = torch.cat([f3, p4_up, u4[:, :32]], dim=1)
            p3 = self.d3(c3)
            h3 = self.p3(c3)

            u3 = F.interpolate(h3, size=f2.shape[2:], mode="bilinear", align_corners=False)
            p3_up = F.interpolate(p3, size=f2.shape[2:], mode="bilinear", align_corners=False)
            c2 = torch.cat([f2, p3_up, u3], dim=1)
            p2 = self.d2(c2)
            h2 = self.p2(c2)

            u2 = F.interpolate(h2, size=f1.shape[2:], mode="bilinear", align_corners=False)
            p2_up = F.interpolate(p2, size=f1.shape[2:], mode="bilinear", align_corners=False)
            log_depth = self.d1(torch.cat([f1, p2_up, u2], dim=1)).clamp(-1.6, 2.5)
            return torch.exp(log_depth).squeeze(1)

    return MicroPyDNet()


def _box_cells(box: np.ndarray, orig_hw: tuple[int, int], out_hw: tuple[int, int]) -> tuple[int, int, int, int]:
    from edge_distance.detector_features import to_letterbox_xyxy

    lb = to_letterbox_xyxy(box[None], orig_hw, GROVE_INPUT_HW)[0]
    sx, sy = out_hw[1] / GROVE_INPUT_HW[1], out_hw[0] / GROVE_INPUT_HW[0]
    x1, y1, x2, y2 = lb[0] * sx, lb[1] * sy, lb[2] * sx, lb[3] * sy
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    hw, hh = 0.25 * (x2 - x1), 0.25 * (y2 - y1)
    ix1, ix2 = max(0, int(np.floor(cx - hw))), min(out_hw[1], int(np.ceil(cx + hw)))
    iy1, iy2 = max(0, int(np.floor(cy - hh))), min(out_hw[0], int(np.ceil(cy + hh)))
    if ix2 <= ix1:
        ix1 = min(max(0, int(round(cx))), out_hw[1] - 1)
        ix2 = ix1 + 1
    if iy2 <= iy1:
        iy1 = min(max(0, int(round(cy))), out_hw[0] - 1)
        iy2 = iy1 + 1
    return iy1, iy2, ix1, ix2


def train_micro_pydnet(nyu: dict, teacher_train_maps: dict[str, np.ndarray] | None, device: str,
                       epochs: int = 35, batch_size: int = 32, lr: float = 1e-3, seed: int = 0) -> tuple[object, list[dict]]:
    """Train MicroPyDNet on NYU-Edge v1 train split (box L1-log + optional train-split teacher dense L1-log)."""
    import cv2
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_micro_pydnet().to(device)
    out_hw = (GROVE_INPUT_HW[0] // 2, GROVE_INPUT_HW[1] // 2)

    def build_split(split_name: str):
        sub = R.subset(nyu, nyu["split"] == split_name)
        by_img: dict[str, dict] = {}
        for i in range(len(sub["key"])):
            img_id = str(sub["key"][i]).split(":", 1)[0]
            rec = by_img.setdefault(img_id, {"boxes": [], "dists": []})
            rec["boxes"].append(sub["box"][i])
            rec["dists"].append(float(sub["distance"][i]))
        items = []
        for img_id, rec in sorted(by_img.items()):
            path = NYU_EDGE_DIR / "images" / f"{int(img_id):04d}.png"
            bgr = cv2.imread(str(path))
            x = letterbox(bgr, GROVE_INPUT_HW).transpose(2, 0, 1)
            cells = [_box_cells(np.asarray(b), bgr.shape[:2], out_hw) for b in rec["boxes"]]
            t_map = None
            if teacher_train_maps and img_id in teacher_train_maps:
                t_lb = letterbox_depth(teacher_train_maps[img_id], GROVE_INPUT_HW)
                t_map = F.interpolate(torch.as_tensor(t_lb)[None, None], size=out_hw, mode="bilinear", align_corners=False)[0, 0].numpy()
            items.append((x, cells, np.log(np.asarray(rec["dists"], np.float32)), t_map))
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
            batch_idx = order[s : s + batch_size]
            xs = torch.as_tensor(np.stack([tr_items[i][0] for i in batch_idx]), device=device)
            preds = model(xs)
            loss = xs.new_tensor(0.0)
            n_boxes = 0
            for b_i, idx in enumerate(batch_idx):
                pmap = preds[b_i]
                for (y1, y2, x1, x2), log_t in zip(tr_items[idx][1], tr_items[idx][2]):
                    loss = loss + torch.abs(torch.log(pmap[y1:y2, x1:x2].mean() + 1e-4) - float(log_t))
                    n_boxes += 1
            loss = loss / max(1, n_boxes)
            if teacher_train_maps:
                t_batch = torch.as_tensor(np.stack([tr_items[i][3] for i in batch_idx]), device=device)
                mask = t_batch > 0.05
                if mask.any():
                    loss = loss + 0.5 * torch.abs(torch.log(preds[mask] + 1e-4) - torch.log(t_batch[mask] + 1e-4)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += float(loss.detach()) * len(batch_idx)
        sched.step()

        model.eval()
        va_errs = []
        with torch.no_grad():
            for s in range(0, len(va_items), batch_size):
                chunk = va_items[s : s + batch_size]
                xs = torch.as_tensor(np.stack([c[0] for c in chunk]), device=device)
                preds = model(xs).cpu().numpy()
                for b_i, item in enumerate(chunk):
                    pmap = preds[b_i]
                    for (y1, y2, x1, x2), log_t in zip(item[1], item[2]):
                        va_errs.append(abs(float(np.median(pmap[y1:y2, x1:x2])) - float(np.exp(log_t))))
        va_mae = float(np.mean(va_errs))
        hist.append({"epoch": ep, "train_loss": tr_loss / len(tr_items), "val_mae_m": va_mae})
        if va_mae < best_val:
            best_val = va_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0:
            print(f"  MicroPyDNet ep {ep:2d}/{epochs}  train_loss {tr_loss / len(tr_items):.4f}  val_mae {va_mae:.4f} m", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def letterbox_depth(depth_hw: np.ndarray, hw: tuple[int, int] = GROVE_INPUT_HW) -> np.ndarray:
    """Letterbox a 2D depth map identically to grove.letterbox (0 padding)."""
    import cv2

    h0, w0 = depth_hw.shape[:2]
    r = min(hw[0] / h0, hw[1] / w0)
    nh, nw = int(round(h0 * r)), int(round(w0 * r))
    img = cv2.resize(depth_hw.astype(np.float32), (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = int(round((hw[0] - nh) / 2 - 0.1))
    left = int(round((hw[1] - nw) / 2 - 0.1))
    out = np.zeros((hw[0], hw[1]), dtype=np.float32)
    out[top : top + nh, left : left + nw] = img
    return out


def predict_micro_pydnet_maps(model, image_paths: dict[str, Path], device: str) -> tuple[dict[str, np.ndarray], float]:
    """Run MicroPyDNet and unletterbox depth maps back to original image sizes."""
    import cv2
    import torch
    import torch.nn.functional as F

    maps, times = {}, []
    with torch.no_grad():
        for key, path in image_paths.items():
            bgr = cv2.imread(str(path))
            h0, w0 = bgr.shape[:2]
            x = torch.as_tensor(letterbox(bgr, GROVE_INPUT_HW).transpose(2, 0, 1)[None], device=device)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = model(x)[0]
            # Map letterboxed prediction back to original pixel grid
            r = min(GROVE_INPUT_HW[0] / h0, GROVE_INPUT_HW[1] / w0)
            nh, nw = int(round(h0 * r)), int(round(w0 * r))
            top = int(round((GROVE_INPUT_HW[0] - nh) / 2 - 0.1))
            left = int(round((GROVE_INPUT_HW[1] - nw) / 2 - 0.1))
            full_lb = F.interpolate(pred[None, None], size=GROVE_INPUT_HW, mode="bilinear", align_corners=False)[0, 0]
            crop = full_lb[top : top + nh, left : left + nw]
            orig = F.interpolate(crop[None, None], size=(h0, w0), mode="bilinear", align_corners=False)[0, 0]
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
            maps[key] = orig.float().cpu().numpy()
    return maps, float(np.median(times)) if times else 0.0


def score_depth_maps(rows: dict, image_keys: list[str], maps: dict[str, np.ndarray],
                     clusters: np.ndarray | None, crop_frac: float) -> dict:
    preds = np.array([pool_depth_box(maps[k], rows["box"][i], crop_frac=crop_frac) for i, k in enumerate(image_keys)],
                     dtype=np.float64)
    true = rows["distance"]
    pt, lo, hi = bootstrap_mae_ci(preds - true, clusters=clusters)
    met = distance_metrics(preds, true)
    return {"mae_m": pt, "ci95": [lo, hi], **{k: met[k] for k in (
        "n", "median_ae_m", "absrel", "delta_1_25", "bucket_acc", "reach_precision", "reach_recall", "reach_f1"
    )}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Task 3 monocular depth baselines (Depth Anything V2 & MicroPyDNet).")
    ap.add_argument("--hf-models", nargs="*", default=list(DEFAULT_HF_MODELS))
    ap.add_argument("--skip-upydnet", action="store_true")
    ap.add_argument("--upydnet-epochs", type=int, default=35)
    ap.add_argument("--detect-csv", type=Path, default=None, help="optional NYU matched detections CSV (e.g. 256x320 int8)")
    ap.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    ap.add_argument("--download", action="store_true", help="allow downloading HF models if not cached")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    _set_online_mode(args.download)
    local_only = not args.download

    sizes = SizeTable.load(SIZE_TABLE_PATH)
    nyu_all = R.nyu_outline_rows(sizes)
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
    if args.detect_csv is not None:
        det_rows, _ = R.nyu_detector_rows(sizes, args.detect_csv)
        sets.insert(1, ("nyu_test_r4a_det", det_rows, [f"nyu:{str(k).split(':', 1)[0]}" for k in det_rows["key"]],
                        np.array([str(k).split(":")[0] for k in det_rows["key"]])))

    unique_imgs: dict[str, Path] = {}
    for _, rows, ikeys, _ in sets:
        for ik in ikeys:
            if ik not in unique_imgs:
                kind, val = ik.split(":", 1)
                if kind == "nyu":
                    unique_imgs[ik] = NYU_EDGE_DIR / "images" / f"{int(val):04d}.png"
                elif kind == "own":
                    unique_imgs[ik] = pl_img[val]
                else:
                    unique_imgs[ik] = OWNCHECK_DIR / val

    results: dict = {}
    teacher_train_maps = None
    for mid in args.hf_models:
        print(f"\n=== Running {mid} on {len(unique_imgs)} test images ({args.device}) ===", flush=True)
        maps, lat_ms = predict_hf_depth_maps(mid, unique_imgs, args.device, local_only=local_only)
        entry = {"model_id": mid, "median_inference_ms": lat_ms, "sets": {}}
        for sname, rows, ikeys, clusters in sets:
            entry["sets"][sname] = {
                "full_box_median": score_depth_maps(rows, ikeys, maps, clusters, crop_frac=1.0),
                "center50_median": score_depth_maps(rows, ikeys, maps, clusters, crop_frac=0.5),
            }
            print(f"  {sname}: full={entry['sets'][sname]['full_box_median']['mae_m']:.3f}m, "
                  f"c50={entry['sets'][sname]['center50_median']['mae_m']:.3f}m", flush=True)
        results[mid] = entry

    if not args.skip_upydnet:
        import torch

        if args.hf_models:
            # Distill on NYU-Edge TRAIN split only (0 test leakage) from first HF teacher
            teacher_id = args.hf_models[0]
            tr_ids = sorted({str(k).split(":", 1)[0] for k in R.subset(nyu_all, nyu_all["split"] == "train")["key"]})
            tr_paths = {i: NYU_EDGE_DIR / "images" / f"{int(i):04d}.png" for i in tr_ids}
            print(f"\n=== Caching {teacher_id} pseudo-depth on {len(tr_paths)} NYU TRAIN images ===", flush=True)
            teacher_train_maps, _ = predict_hf_depth_maps(teacher_id, tr_paths, args.device, local_only=local_only)

        print(f"\n=== Training MicroPyDNet (Peluso et al. 2020 style) on NYU-Edge train ({args.upydnet_epochs} ep) ===", flush=True)
        upyd, hist = train_micro_pydnet(nyu_all, teacher_train_maps, args.device, epochs=args.upydnet_epochs)
        n_p = sum(p.numel() for p in upyd.parameters())
        maps_u, lat_u = predict_micro_pydnet_maps(upyd, unique_imgs, args.device)
        u_entry = {"params": int(n_p), "median_inference_ms": lat_u, "distilled": teacher_train_maps is not None,
                   "history": hist, "sets": {}}
        for sname, rows, ikeys, clusters in sets:
            u_entry["sets"][sname] = {
                "full_box_median": score_depth_maps(rows, ikeys, maps_u, clusters, crop_frac=1.0),
                "center50_median": score_depth_maps(rows, ikeys, maps_u, clusters, crop_frac=0.5),
            }
            print(f"  MicroPyDNet {sname}: full={u_entry['sets'][sname]['full_box_median']['mae_m']:.3f}m, "
                  f"c50={u_entry['sets'][sname]['center50_median']['mae_m']:.3f}m", flush=True)
        results["MicroPyDNet"] = u_entry

        stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        ckpt_dir = PROJECT_ROOT / "module3_edge" / "edge_bench" / "runs" / f"upydnet_{stamp}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(upyd.state_dict(), ckpt_dir / "model.pt")
        upyd_cpu = upyd.cpu().eval()
        torch.onnx.export(upyd_cpu, torch.zeros(1, 3, *GROVE_INPUT_HW), str(ckpt_dir / "upydnet.onnx"),
                          opset_version=18, input_names=["images"], output_names=["depth"], dynamo=False)
    else:
        stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")

    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / f"depth_baselines_{stamp}.json"
    out_md = args.out / f"depth_baselines_{stamp}.md"
    payload = {"script": "module3_edge/edge_bench/depth_baselines.py", "date": dt.datetime.now().isoformat(timespec="seconds"),
               "device": args.device, "results": results}
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [f"# Monocular Depth Baselines ({stamp})", "",
             "| Model | Set | Pooling | n | MAE (m) [95% CI] | AbsRel | δ<1.25 | Reach P/R/F1 | Infer ms |",
             "|---|---|---|---:|---|---|---|---|---:|"]
    for mname, entry in results.items():
        lat = entry["median_inference_ms"]
        for sname, pools in entry["sets"].items():
            for pname, r in pools.items():
                ci = r["ci95"]
                rp, rr, rf = (f"{r[k]:.3f}" if r.get(k) is not None else "—"
                              for k in ("reach_precision", "reach_recall", "reach_f1"))
                lines.append(f"| {mname} | {sname} | {pname} | {r['n']} | {r['mae_m']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | "
                             f"{r['absrel']:.3f} | {r['delta_1_25']:.3f} | {rp}/{rr}/{rf} | {lat:.1f} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_json}\nwrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

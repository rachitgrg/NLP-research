# edge_export/vela_upydnet.py
# ─────────────────────────────────────────────────────────────
# Module 3 – Export, Vela-compile, and score MicroPyDNet in
# TFLite fp32 and full-integer int8 (Task 3 / Review C3 hardware check).
#
# Usage (from module3_edge/, chip environment):
#   ..\.venv-chip\Scripts\python -B edge_export\vela_upydnet.py \
#       --onnx edge_bench\runs\upydnet_<stamp>\upydnet.onnx \
#       --calib-dir edge_export\out\2026-12-07_r4a_ep200_with_feat \
#       --detect-csv ..\data\nyu_edge\detections\r4a_test_2026-12-07_190857.csv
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

from edge_bench.depth_baselines import OUT_DIR as DEPTH_OUT_DIR, build_micro_pydnet, score_depth_maps  # noqa: E402
from edge_config.config import MODULE_ROOT, NYU_EDGE_DIR, OWNCHECK_DIR, PROJECT_ROOT, SIZE_TABLE_PATH  # noqa: E402
from edge_distance import rows as R  # noqa: E402
from edge_distance.features import SizeTable  # noqa: E402
from edge_export.export_models import OUT_ROOT, build_image_calibration, calibration_images, file_info  # noqa: E402
from edge_export.grove import GROVE_INPUT_HW, dequantize, letterbox, onnx_to_int8_tflite, quantize, run_vela  # noqa: E402


def latest_upydnet_onnx() -> Path:
    runs = sorted((PROJECT_ROOT / "module3_edge" / "edge_bench" / "runs").glob("upydnet_*/upydnet.onnx"))
    if not runs:
        raise SystemExit("no upydnet_*/upydnet.onnx found under module3_edge/edge_bench/runs; pass --onnx")
    return runs[-1]


def export_clean_upydnet_onnx(pt_path: Path, onnx_out: Path) -> Path:
    """Re-export MicroPyDNet weights without dynamic Resize/Slice/Squeeze ops that fail in onnx2tf."""
    import torch
    import torch.nn.functional as F

    inner = build_micro_pydnet().eval()
    inner.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))

    class CleanMicroPyDNet(torch.nn.Module):
        """Algebraically identical wrapper using static scale_factor=2, 1x1 channel-select conv, and 4D output."""

        def __init__(self, net):
            super().__init__()
            self.m = net
            self.register_buffer("sel32", torch.eye(32, 64).view(32, 64, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            f1 = self.m.e1(x)
            f2 = self.m.e2(f1)
            f3 = self.m.e3(f2)
            f4 = self.m.e4(f3)
            u4 = F.interpolate(f4, scale_factor=2.0, mode="bilinear", align_corners=False)
            p4_up = F.interpolate(self.m.d4(f4), scale_factor=2.0, mode="bilinear", align_corners=False)
            c3 = torch.cat([f3, p4_up, F.conv2d(u4, self.sel32)], dim=1)
            p3 = self.m.d3(c3)
            h3 = self.m.p3(c3)
            u3 = F.interpolate(h3, scale_factor=2.0, mode="bilinear", align_corners=False)
            p3_up = F.interpolate(p3, scale_factor=2.0, mode="bilinear", align_corners=False)
            c2 = torch.cat([f2, p3_up, u3], dim=1)
            p2 = self.m.d2(c2)
            h2 = self.m.p2(c2)
            u2 = F.interpolate(h2, scale_factor=2.0, mode="bilinear", align_corners=False)
            p2_up = F.interpolate(p2, scale_factor=2.0, mode="bilinear", align_corners=False)
            log_d = self.m.d1(torch.cat([f1, p2_up, u2], dim=1)).clamp(-1.6, 2.5)
            return torch.exp(log_d)

    clean = CleanMicroPyDNet(inner).eval()
    probe = torch.rand(1, 3, *GROVE_INPUT_HW)
    with torch.no_grad():
        max_diff = float((inner(probe) - clean(probe)[:, 0]).abs().max())
    if max_diff > 1e-5:
        raise RuntimeError(f"CleanMicroPyDNet diverged from MicroPyDNet by {max_diff}")
    torch.onnx.export(clean, torch.zeros(1, 3, *GROVE_INPUT_HW), str(onnx_out), opset_version=18,
                      input_names=["images"], output_names=["depth"], dynamo=False)
    return onnx_out


def unletterbox_depth_map(pred_hw: np.ndarray, orig_hw: tuple[int, int],
                          input_hw: tuple[int, int] = GROVE_INPUT_HW) -> np.ndarray:
    """Resize 2D letterboxed depth map back to orig_hw using bilinear interpolation."""
    import cv2

    p = np.asarray(pred_hw, dtype=np.float32).squeeze()
    if p.ndim != 2:
        raise ValueError(f"expected 2D depth map after squeeze, got {p.shape}")
    h0, w0 = orig_hw
    r = min(input_hw[0] / h0, input_hw[1] / w0)
    nh, nw = int(round(h0 * r)), int(round(w0 * r))
    top = int(round((input_hw[0] - nh) / 2 - 0.1))
    left = int(round((input_hw[1] - nw) / 2 - 0.1))
    full_lb = cv2.resize(p, (input_hw[1], input_hw[0]), interpolation=cv2.INTER_LINEAR)
    crop = full_lb[top : top + nh, left : left + nw]
    return cv2.resize(crop, (w0, h0), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def run_tflite_depth_maps(tflite_path: Path, image_paths: dict[str, Path],
                          input_hw: tuple[int, int] = GROVE_INPUT_HW,
                          threads: int = 4) -> tuple[dict[str, np.ndarray], float]:
    """Evaluate a float32 or int8 TFLite depth model over unique images and record CPU ms."""
    import cv2
    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_path=str(tflite_path), num_threads=threads)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    nchw = tuple(int(v) for v in inp["shape"]) == (1, 3, input_hw[0], input_hw[1])

    maps: dict[str, np.ndarray] = {}
    times: list[float] = []
    for idx, (key, path) in enumerate(image_paths.items(), 1):
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise SystemExit(f"cannot read {path}")
        x_f32 = letterbox(bgr, input_hw)[None]
        if nchw:
            x_f32 = x_f32.transpose(0, 3, 1, 2)
        t0 = time.perf_counter()
        if inp["dtype"] in (np.int8, np.uint8):
            scale, zp = inp["quantization"]
            x = quantize(x_f32, scale, zp, inp["dtype"])
        else:
            x = x_f32.astype(inp["dtype"])
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        y = interp.get_tensor(out_det["index"])
        if out_det["dtype"] in (np.int8, np.uint8):
            y = dequantize(y, *out_det["quantization"])
        maps[key] = unletterbox_depth_map(y, bgr.shape[:2], input_hw)
        times.append((time.perf_counter() - t0) * 1000.0)
        if idx % 200 == 0:
            print(f"  {tflite_path.name}: {idx}/{len(image_paths)} images", flush=True)
    return maps, float(np.median(times)) if times else 0.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert MicroPyDNet ONNX -> TFLite fp32/int8 -> Vela and benchmark.")
    ap.add_argument("--onnx", type=Path, default=None, help="upydnet.onnx path (default latest in edge_bench/runs)")
    ap.add_argument("--calib-dir", type=Path, default=None, help="optional export dir with calib_images.npy/test_images.npy")
    ap.add_argument("--detect-csv", type=Path, default=None, help="optional NYU matched detections CSV")
    ap.add_argument("--out", type=Path, default=None, help="export folder (default edge_export/out/upydnet_<stamp>)")
    ap.add_argument("--report-out", type=Path, default=DEPTH_OUT_DIR, help="report directory for json/md")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)

    onnx_path = args.onnx or latest_upydnet_onnx()
    if not onnx_path.is_file():
        raise SystemExit(f"missing ONNX model: {onnx_path}")

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = args.out or OUT_ROOT / f"upydnet_{stamp}"
    if out.exists() and any(out.iterdir()):
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    calib = args.calib_dir / "calib_images.npy" if args.calib_dir else None
    test = args.calib_dir / "test_images.npy" if args.calib_dir else None
    if calib and test and calib.is_file() and test.is_file():
        calib_p, test_p = calib, test
    else:
        calib_p, test_p = build_image_calibration(calibration_images(), out)

    local_onnx = out / "upydnet.onnx"
    pt_path = onnx_path.with_name("model.pt")
    if pt_path.is_file():
        export_clean_upydnet_onnx(pt_path, local_onnx)
    else:
        shutil.copy2(onnx_path, local_onnx)
    files = onnx_to_int8_tflite(local_onnx, out / "tf", calib_p, test_p, input_name="images")
    vela = run_vela(files["int8"], out / "vela")
    print(f"Vela MicroPyDNet int8: {vela['inference_ms']:.2f} ms, SRAM {vela['sram_kib']:.1f} KiB, "
          f"flash {vela['flash_kib']:.1f} KiB, NPU ops {vela['npu_ops']}, CPU ops {vela['cpu_ops']}", flush=True)

    sizes = SizeTable.load(SIZE_TABLE_PATH)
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
    for variant, tpath in (("tflite_fp32", files["fp32"]), ("tflite_int8", files["int8"])):
        maps, cpu_ms = run_tflite_depth_maps(tpath, unique_imgs, threads=args.threads)
        entry = {"cpu_median_ms": cpu_ms, "sets": {}}
        for sname, rows, ikeys, clusters in sets:
            entry["sets"][sname] = {
                "full_box_median": score_depth_maps(rows, ikeys, maps, clusters, crop_frac=1.0),
                "center50_median": score_depth_maps(rows, ikeys, maps, clusters, crop_frac=0.5),
            }
        results[f"MicroPyDNet_{variant}"] = entry

    manifest = {
        "script": "module3_edge/edge_export/vela_upydnet.py",
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "source_onnx": str(onnx_path.relative_to(MODULE_ROOT)) if onnx_path.is_relative_to(MODULE_ROOT) else str(onnx_path),
        "files": {
            "onnx_fp32": file_info(local_onnx),
            "tflite_fp32": file_info(files["fp32"]),
            "tflite_int8": file_info(files["int8"]),
            "vela_tflite": file_info(Path(vela["vela_tflite"])),
        },
        "vela": {k: v for k, v in vela.items() if k != "vela_tflite"},
        "results": results,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    args.report_out.mkdir(parents=True, exist_ok=True)
    out_json = args.report_out / f"vela_upydnet_{stamp}.json"
    out_md = args.report_out / f"vela_upydnet_{stamp}.md"
    out_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    lines = [
        f"# MicroPyDNet TFLite & Ethos-U55 Vela Compile ({stamp})",
        "",
        f"- **Vela 5.2.0 (`int8`)**: `{vela['inference_ms']:.2f} ms` | SRAM `{vela['sram_kib']:.1f} KiB` | "
        f"Flash `{vela['flash_kib']:.1f} KiB` | NPU ops `{vela['npu_ops']}` | CPU ops `{vela['cpu_ops']}` | "
        f"int8 weights `{files['int8'].stat().st_size / 1024:.1f} KiB`",
        "",
        "| Variant | Set | Pooling | n | MAE (m) [95% CI] | AbsRel | δ<1.25 | Reach P/R/F1 | CPU ms |",
        "|---|---|---|---:|---|---|---|---|---:|",
    ]
    for vname, entry in results.items():
        lat = entry["cpu_median_ms"]
        for sname, pools in entry["sets"].items():
            for pname, r in pools.items():
                ci = r["ci95"]
                rp, rr, rf = (f"{r[k]:.3f}" if r.get(k) is not None else "—"
                              for k in ("reach_precision", "reach_recall", "reach_f1"))
                lines.append(f"| {vname} | {sname} | {pname} | {r['n']} | {r['mae_m']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | "
                             f"{r['absrel']:.3f} | {r['delta_1_25']:.3f} | {rp}/{rr}/{rf} | {lat:.1f} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'manifest.json'}\nwrote {out_json}\nwrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

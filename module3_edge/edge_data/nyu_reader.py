# edge_data/nyu_reader.py
# ─────────────────────────────────────────────────────────────
# Module 3 – read-only access to NYU Depth V2 `nyu_depth_v2_labeled.mat`
# (WORK.md M2 step 2).
#
# The file is MATLAB v7.3 (HDF5).  MATLAB stores arrays column-major, so
# h5py sees every axis reversed (checked 2026-11-07, h5py 3.16.0):
#   images     (1449, 3, 640, 480) uint8   → image i = images[i].transpose(2, 1, 0)  (480×640×3, RGB)
#   depths     (1449, 640, 480) float32    → depths[i].T     (480×640, metres, in-painted)
#   rawDepths  (1449, 640, 480) float32    → rawDepths[i].T  (480×640, metres, 0 = no reading)
#   labels     (1449, 640, 480) uint16     → labels[i].T     (0 = unlabelled, 1..894 = names[label-1])
#   instances  (1449, 640, 480) uint8      → instances[i].T  (instance number within a label)
#   names (1, 894), scenes (1, 1449), sceneTypes (1, 1449), raw*Filenames (1, 1449): cells of
#   object references to MATLAB char arrays (uint16 code points); accelData (4, 1449);
#   namesToIds: containers.Map (not readable with h5py; `names` is used instead).
# Index i here is 0-based; MATLAB/splits.mat indices are 1-based.
#
# Usage (from module3_edge/), prints every key and writes preview PNGs:
#   ..\.venv\Scripts\python edge_data\nyu_reader.py --preview 0
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import NYU_EDGE_DIR, NYU_RAW_DIR  # noqa: E402

MAT_NAME = "nyu_depth_v2_labeled.mat"
IMAGE_H, IMAGE_W = 480, 640


# ── axis order (pure numpy, tested) ───────────────────────────
def mat_to_hw(arr: np.ndarray) -> np.ndarray:
    """One stored (W, H) map → (H, W)."""
    return np.ascontiguousarray(np.asarray(arr).T)


def mat_to_rgb(arr: np.ndarray) -> np.ndarray:
    """One stored (3, W, H) image → (H, W, 3) RGB."""
    return np.ascontiguousarray(np.asarray(arr).transpose(2, 1, 0))


def chars_to_str(codes: np.ndarray) -> str:
    """MATLAB char array (uint16 code points, any shape) → str."""
    return "".join(chr(int(c)) for c in np.asarray(codes).ravel(order="F") if int(c) != 0)


class NYUReader:
    """Read-only view of the labelled NYU Depth V2 file. Use as a context manager."""

    def __init__(self, path: Path | None = None):
        import h5py

        self.path = Path(path) if path else NYU_RAW_DIR / MAT_NAME
        self._f = h5py.File(self.path, "r")

    def __enter__(self) -> "NYUReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._f.close()

    def describe(self) -> list[dict]:
        """Every top-level key with shape, dtype and MATLAB class."""
        import h5py

        rows = []
        for key in self._f.keys():
            obj = self._f[key]
            if isinstance(obj, h5py.Dataset):
                mc = obj.attrs.get("MATLAB_class", b"")
                rows.append({"key": key, "shape": tuple(obj.shape), "dtype": str(obj.dtype),
                             "matlab_class": mc.decode() if isinstance(mc, bytes) else str(mc)})
            else:
                rows.append({"key": key, "shape": None, "dtype": "group", "matlab_class": ""})
        return rows

    def __len__(self) -> int:
        return int(self._f["images"].shape[0])

    def cell_strings(self, key: str) -> list[str]:
        refs = self._f[key][()].ravel(order="F")
        return [chars_to_str(self._f[r][()]) for r in refs]

    def names(self) -> list[str]:
        """Class names; label value L (1-based) is names[L - 1]."""
        return self.cell_strings("names")

    def image(self, i: int) -> np.ndarray:
        return mat_to_rgb(self._f["images"][i])

    def raw_depth(self, i: int) -> np.ndarray:
        return mat_to_hw(self._f["rawDepths"][i])

    def depth(self, i: int) -> np.ndarray:
        return mat_to_hw(self._f["depths"][i])

    def labels(self, i: int) -> np.ndarray:
        return mat_to_hw(self._f["labels"][i])

    def instances(self, i: int) -> np.ndarray:
        return mat_to_hw(self._f["instances"][i])


def depth_to_color(depth: np.ndarray, max_m: float = 10.0) -> np.ndarray:
    """Depth (m) → BGR colour image for viewing; 0 (no reading) is black."""
    import cv2

    scaled = np.clip(depth / max_m * 255.0, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    color[depth <= 0] = 0
    return color


def write_previews(reader: NYUReader, i: int, out_dir: Path) -> list[Path]:
    """RGB, raw depth and label previews of image i, plus a side-by-side sheet."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    rgb = reader.image(i)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    raw = depth_to_color(reader.raw_depth(i))
    filled = depth_to_color(reader.depth(i))
    lab = reader.labels(i)
    lab_col = cv2.applyColorMap(((lab.astype(np.int64) * 37) % 255).astype(np.uint8), cv2.COLORMAP_HSV)
    lab_col[lab == 0] = 0
    paths = {"rgb": bgr, "rawdepth": raw, "depth_filled": filled, "labels": lab_col}
    written = []
    for name, img in paths.items():
        p = out_dir / f"preview_{i:04d}_{name}.png"
        cv2.imwrite(str(p), img)
        written.append(p)
    sheet = np.vstack([np.hstack([bgr, raw]), np.hstack([filled, lab_col])])
    p = out_dir / f"preview_{i:04d}_sheet.png"
    cv2.imwrite(str(p), sheet)
    written.append(p)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Describe the NYU labelled .mat and write preview images.")
    parser.add_argument("--mat", default=str(NYU_RAW_DIR / MAT_NAME))
    parser.add_argument("--preview", type=int, nargs="*", default=[0], help="0-based image indices to preview")
    parser.add_argument("--out", default=str(NYU_EDGE_DIR / "preview"))
    args = parser.parse_args()

    with NYUReader(Path(args.mat)) as r:
        for row in r.describe():
            print(f"{row['key']:<20} {str(row['shape']):<24} {row['dtype']:<8} {row['matlab_class']}")
        names = r.names()
        print(f"{len(r)} images, {len(names)} class names; first: {names[:5]}")
        for i in args.preview:
            lab = r.labels(i)
            raw = r.raw_depth(i)
            print(f"image {i}: scene {r.cell_strings('scenes')[i]!r}, labels {int(lab.min())}..{int(lab.max())}, "
                  f"rawDepth valid {float((raw > 0).mean()):.3f}, range {float(raw[raw > 0].min()):.2f}–"
                  f"{float(raw.max()):.2f} m")
            for p in write_previews(r, i, Path(args.out)):
                print(f"  wrote {p}")


if __name__ == "__main__":
    main()

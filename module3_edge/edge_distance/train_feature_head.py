# edge_distance/train_feature_head.py
# ─────────────────────────────────────────────────────────────
# Module 3 – train the feature-aware distance head (EXP-20).  CPU, about
# as fast as the M5 model.  Ask the user before the run (it is training).
#
# Data: NYU-Edge v1 train (fit) / val (early stopping), outline boxes,
# features from build_feature_cache.py (rows aligned by key).  Same rules
# as train_distance.py (feature_head.train_head).
#
# Output (gitignored): DISTANCE_RUNS_DIR/<stamp>_feathead/model.pt +
# config.json (feature cache, detector, sizes, history, git commit).
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_distance\train_feature_head.py --features edge_distance\runs\features_<stamp>
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import DISTANCE_RUNS_DIR, MODULE_ROOT, SIZE_TABLE_PATH  # noqa: E402
from edge_distance import rows as R  # noqa: E402
from edge_distance.features import FEATURE_NAMES, SizeTable  # noqa: E402

HIDDEN, FEAT_PROJ = 32, 16


def load_cache(folder: Path) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """{set: {key: feature vector}} and the cache's meta."""
    z = np.load(folder / "features.npz", allow_pickle=False)
    sets = {}
    for name in {k.rsplit("_", 1)[0] for k in z.files}:
        keys, feats = z[f"{name}_keys"], z[f"{name}_feats"]
        sets[name] = dict(zip(keys.tolist(), feats))
    return sets, json.loads((folder / "meta.json").read_text(encoding="utf-8"))


def aligned(rows: dict, feats_by_key: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(geometric + image features, best prior, mask of rows that have features) for a row set."""
    geom, prior = R.features(rows)
    has = np.array([str(k) in feats_by_key for k in rows["key"]], dtype=bool)
    dim = len(next(iter(feats_by_key.values()))) if feats_by_key else 0
    img = np.stack([feats_by_key.get(str(k), np.zeros(dim, np.float32)) for k in rows["key"]]) if len(rows["key"]) \
        else np.zeros((0, dim), np.float32)
    return np.concatenate([geom, img], 1).astype(np.float32), prior, has


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the feature-aware distance head (EXP-20).")
    ap.add_argument("--features", type=Path, required=True, help="build_feature_cache.py output folder")
    ap.add_argument("--mix-cache", type=Path, default=None, help="optional extra cache (e.g. int8) to mix into train/val")
    ap.add_argument("--feature-noise", type=float, default=0.0, help="Gaussian noise std in normalised units on neck features")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import torch

    from edge_distance.feature_head import FeatureDistanceHead, n_params, train_head

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    cache, cmeta = load_cache(args.features)
    extra_cache = load_cache(args.mix_cache)[0] if args.mix_cache else None
    nyu = R.nyu_outline_rows(SizeTable.load(SIZE_TABLE_PATH))
    data = {}
    for split in ("train", "val"):
        rows = R.subset(nyu, nyu["split"] == split)
        x, prior, has = aligned(rows, cache["nyu"])
        if not has.all():
            raise SystemExit(f"{(~has).sum()} {split} rows have no features; rebuild the cache")
        y = np.log(rows["distance"]) - np.log(prior)
        if extra_cache is not None:
            xm, _, hasm = aligned(rows, extra_cache["nyu"])
            if not hasm.all():
                raise SystemExit(f"{(~hasm).sum()} {split} rows missing in --mix-cache")
            x = np.concatenate([x, xm], 0)
            y = np.concatenate([y, y], 0)
        data[split] = (x, y)
    n_feat = data["train"][0].shape[1] - len(FEATURE_NAMES)
    model = FeatureDistanceHead(len(FEATURE_NAMES), n_feat, HIDDEN, FEAT_PROJ)
    model, hist = train_head(model, *data["train"], *data["val"], seed=args.seed, verbose=True,
                             feature_noise_std=args.feature_noise)

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run = DISTANCE_RUNS_DIR / f"{stamp}_feathead"
    run.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), run / "model.pt")
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=MODULE_ROOT).stdout.strip()
    except OSError:
        commit = ""
    best = min(hist, key=lambda h: h["val_l1_log"])
    cfg = {"script": "module3_edge/edge_distance/train_feature_head.py", "date": dt.datetime.now().isoformat(timespec="seconds"),
           "git_commit": commit, "features": args.features.name, "detector": cmeta["detector"],
           "mix_cache": args.mix_cache.name if args.mix_cache else None, "feature_noise": float(args.feature_noise),
           "n_geom": len(FEATURE_NAMES), "n_feat": n_feat, "hidden": HIDDEN, "feat_proj": FEAT_PROJ,
           "params": n_params(model), "seed": args.seed, "rows": {k: int(len(v[1])) for k, v in data.items()},
           "best_epoch": best["epoch"], "best_val_l1_log": best["val_l1_log"], "epochs_run": len(hist),
           "rules": "as train_distance.py: L1 log, Adam 1e-3, wd 1e-4, batch 256, <=300 epochs, patience 30",
           "size_table": SIZE_TABLE_PATH.name, "history": hist}
    (run / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"wrote {run} ({cfg['params']:,} params, best epoch {best['epoch']}, val L1(log) {best['val_l1_log']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

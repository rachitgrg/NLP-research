# edge_distance/train_distance.py
# ─────────────────────────────────────────────────────────────
# Module 3 – train the distance correction (WORK.md M5 step 4, EXP-14).
#
# Data: NYU-Edge v1 train (outline boxes, sizes from the "nyu" name space
# of the size table); model selection on the scene-grouped val split.
# Loss: L1 on log distance = |log prior + correction − log true|.
# Adam lr 1e-3, weight decay 1e-4, batch 256, ≤ 300 epochs, early stop
# after 30 epochs without a better val loss (best weights kept), seed 0.
# Variants: plain, and "jitter" (each box edge moved by a uniform ±10 % of
# the box size, new draw every epoch; val without jitter) so the model is
# used to looser detector boxes.
#
# Output: DISTANCE_RUNS_DIR/<YYYY-MM-DD_HHMMSS>_<variant>/model.pt +
# config.json (gitignored).  CPU only, 2 threads (the GPU trains pico-A).
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_distance\train_distance.py            # both variants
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

JITTER_FRAC = 0.10
DEFAULTS = {"lr": 1e-3, "weight_decay": 1e-4, "batch": 256, "max_epochs": 300, "patience": 30, "seed": 0}


def train_model(train: dict, val: dict, jitter: float = 0.0, lr: float = 1e-3, weight_decay: float = 1e-4,
                batch: int = 256, max_epochs: int = 300, patience: int = 30, seed: int = 0, verbose: bool = False):
    """Returns (model with the best val weights, history list of dicts)."""
    import torch

    from edge_distance.model import DistanceMLP

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_tr, p_tr = R.features(train)
    x_va, p_va = R.features(val)
    y_tr, y_va = np.log(train["distance"]), np.log(val["distance"])
    model = DistanceMLP()
    model.set_normalisation(x_tr)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    xv = torch.as_tensor(x_va)
    tv = torch.as_tensor(y_va - np.log(p_va), dtype=torch.float32)       # target log correction
    best, best_state, since, hist = float("inf"), None, 0, []
    cam = train["cam"]
    for ep in range(1, max_epochs + 1):
        if jitter > 0:
            x_ep, p_ep = R.features(train, R.jitter_boxes(train["box"], rng, jitter, cam.width, cam.height))
        else:
            x_ep, p_ep = x_tr, p_tr
        xt = torch.as_tensor(x_ep)
        tt = torch.as_tensor(y_tr - np.log(p_ep), dtype=torch.float32)
        model.train()
        perm = torch.as_tensor(rng.permutation(len(tt)))
        total = 0.0
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            loss = (model(xt[idx]) - tt[idx]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            vloss = float((model(xv) - tv).abs().mean())
        hist.append({"epoch": ep, "train_l1_log": total / len(tt), "val_l1_log": vloss})
        if verbose and (ep % 25 == 0 or ep == 1):
            print(f"  epoch {ep:3d}  train {total / len(tt):.4f}  val {vloss:.4f}", flush=True)
        if vloss < best - 1e-6:
            best, since = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=MODULE_ROOT).stdout.strip()
    except OSError:
        return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the distance correction on NYU-Edge v1.")
    ap.add_argument("--variants", nargs="+", default=["plain", "jitter"], choices=["plain", "jitter"])
    args = ap.parse_args(argv)

    import torch

    from edge_distance.model import n_params

    torch.set_num_threads(2)
    sizes = SizeTable.load(SIZE_TABLE_PATH)
    nyu = R.nyu_outline_rows(sizes)
    train, val = R.subset(nyu, nyu["split"] == "train"), R.subset(nyu, nyu["split"] == "val")
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    for variant in args.variants:
        jit = JITTER_FRAC if variant == "jitter" else 0.0
        print(f"{variant}: {len(train['distance'])} train / {len(val['distance'])} val rows", flush=True)
        model, hist = train_model(train, val, jitter=jit, verbose=True, **DEFAULTS)
        best = min(hist, key=lambda h: h["val_l1_log"])
        out = DISTANCE_RUNS_DIR / f"{stamp}_{variant}"
        out.mkdir(parents=True, exist_ok=False)
        torch.save(model.state_dict(), out / "model.pt")
        cfg = {"script": "module3_edge/edge_distance/train_distance.py", "date": dt.datetime.now().isoformat(timespec="seconds"),
               "git_commit": _git_commit(), "variant": variant, "jitter_frac": jit, **DEFAULTS,
               "features": list(FEATURE_NAMES), "n_params": n_params(model), "architecture": "17-32-32-1 ReLU MLP, "
               "output = log correction of best_prior", "data": "NYU-Edge v1 train (fit) / val (selection), outline boxes",
               "size_table": SIZE_TABLE_PATH.name, "rows": {"train": len(train["distance"]), "val": len(val["distance"])},
               "epochs_run": len(hist), "best_epoch": best["epoch"], "best_val_l1_log": best["val_l1_log"],
               "versions": {"torch": torch.__version__, "numpy": np.__version__}, "history": hist}
        (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"{variant}: {n_params(model)} params, best epoch {best['epoch']} (val L1-log {best['val_l1_log']:.4f}), "
              f"saved {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

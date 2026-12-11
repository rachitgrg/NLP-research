# tests/test_feature_head.py
# Module 3 – feature-aware distance head (EXP-20): box pooling on the
# detector's neck maps, letterbox box mapping, the head's zero start and
# standardised export path, training on a synthetic signal, the feature
# cache round trip, the exported detector's extra feature outputs, and
# that the board-path detector ignores them.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from edge_distance import detector_features as DF
from edge_distance.feature_head import FeatureDistanceHead, StandardisedHead, n_params, train_head
from edge_export import grove as G

PICO_R3 = Path(__file__).resolve().parents[1] / "edge_training" / "runs" / "pico_a_r3_49c_320_2026-11-09" / "weights" / "best.pt"


def test_box_pool_mean_and_centre_fallback():
    feat = np.arange(2 * 4 * 5, dtype=np.float32).reshape(2, 4, 5)
    # stride 8: cell centres at 4, 12, 20, 28, 36 (x) and 4, 12, 20, 28 (y)
    v = DF.box_pool(feat, (10, 10, 22, 22), 8)                 # cells x 1..2, y 1..2
    assert np.allclose(v, feat[:, 1:3, 1:3].reshape(2, -1).mean(1))
    tiny = DF.box_pool(feat, (17, 9, 18, 10), 8)               # no centre inside → centre cell (2, 1)
    assert np.allclose(tiny, feat[:, 1, 2])


def test_letterbox_box_mapping_inverts():
    b = np.array([[300.0, 100.0, 400.0, 200.0]])
    lb = DF.to_letterbox_xyxy(b, (480, 640))
    assert np.allclose(lb, [[150, 58, 200, 108]])
    assert np.allclose(G.unletterbox_xyxy(lb, (256, 320), (480, 640)), b)


def test_head_starts_at_prior_and_export_wrapper_matches():
    head = FeatureDistanceHead(17, 96)
    x = np.random.default_rng(0).normal(size=(5, 113)).astype(np.float32)
    prior = np.linspace(0.5, 3.0, 5)
    assert np.allclose(head.predict(x, prior), prior)           # zero output layer → prior
    head.set_normalisation(x)
    torch.nn.init.normal_(head.net[-1].weight)
    z = (torch.as_tensor(x) - head.mean) / head.std
    assert torch.allclose(StandardisedHead(head)(z), head(torch.as_tensor(x)), atol=1e-6)
    assert n_params(head) == 96 * 16 + 16 + (17 + 16) * 32 + 32 + 32 * 32 + 32 + 33


def test_train_head_learns_feature_signal():
    rng = np.random.default_rng(0)
    n = 600
    geom = rng.normal(size=(n, 3)).astype(np.float32)
    img = rng.normal(size=(n, 4)).astype(np.float32)
    target = 0.3 * img[:, 0]                                    # the log correction lives in the image features
    x = np.concatenate([geom, img], 1)
    model, hist = train_head(FeatureDistanceHead(3, 4), x[:500], target[:500], x[500:], target[500:],
                             max_epochs=60, patience=60)
    with torch.no_grad():
        err = float((model(torch.as_tensor(x[500:])) - torch.as_tensor(target[500:])).abs().mean())
    assert err < 0.5 * float(np.abs(target[500:]).mean()) and hist[-1]["epoch"] <= 60


def test_cache_round_trip_and_alignment(tmp_path):
    from edge_distance.train_feature_head import load_cache

    np.savez_compressed(tmp_path / "features.npz", nyu_keys=np.array(["1:cup:1", "2:bed:1"]),
                        nyu_feats=np.ones((2, 3), np.float32), owncheck_frames_keys=np.array(["S1/P01/a3/f00.jpg"]),
                        owncheck_frames_feats=np.zeros((1, 3), np.float32))
    (tmp_path / "meta.json").write_text(json.dumps({"detector": {"path": "x"}}), encoding="utf-8")
    sets, meta = load_cache(tmp_path)
    assert set(sets) == {"nyu", "owncheck_frames"} and sets["nyu"]["2:bed:1"].shape == (3,)


def test_exported_detector_ignores_feature_outputs():
    from edge_detectors.raw_export import ExportedDetector

    det = ExportedDetector.__new__(ExportedDetector)
    det.hw, det.strides, det.nc = (256, 320), (8, 16, 32), 49
    outs = []
    for (h, w) in G.level_shapes((256, 320)):
        outs += [np.zeros((1, 4, h, w)), np.zeros((1, 49, h, w))]
    outs += [np.zeros((1, 32, 32, 40)), np.zeros((1, 64, 16, 20))]   # feat_p3, feat_p4
    boxes, logits = det._levels(outs, nchw=True)
    assert [b.shape[1] for b in boxes] == [4, 4, 4] and [c.shape[1] for c in logits] == [49, 49, 49]


@pytest.mark.skipif(not PICO_R3.is_file(), reason="pico-A run-3 weights not present")
def test_detector_features_and_feature_export_agree(tmp_path):
    import cv2
    import onnxruntime as ort

    fx = DF.DetectorFeatures(PICO_R3)
    assert fx.strides == [8, 16] and fx.dim == sum(fx.channels)
    img = np.random.default_rng(1).integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    f = fx.extract(img, np.array([[100, 100, 300, 260], [10, 10, 14, 14]]))
    assert f.shape == (2, fx.dim) and np.isfinite(f).all()
    info = G.export_detector_onnx(PICO_R3, tmp_path / "p.onnx", with_features=True)
    assert list(info["outputs"])[-2:] == ["feat_p3", "feat_p4"]
    sess = ort.InferenceSession(str(tmp_path / "p.onnx"))
    x = G.letterbox(img)[None].transpose(0, 3, 1, 2)
    outs = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {"images": x})))
    lb = DF.to_letterbox_xyxy(np.array([[100, 100, 300, 260]]), (480, 640))[0]
    board = np.concatenate([DF.box_pool(outs["feat_p3"][0], lb, 8), DF.box_pool(outs["feat_p4"][0], lb, 16)])
    assert np.allclose(board, f[0], atol=1e-3)                  # firmware pooling = training features
    assert cv2 is not None


def test_exported_detector_extracts_nchw_and_nhwc_features_with_cache():
    from edge_detectors.raw_export import ExportedDetector

    for layout in ("nchw", "nhwc"):
        det = ExportedDetector.__new__(ExportedDetector)
        det.path, det.hw, det.strides, det.nc = Path("m.tflite"), (256, 320), (8, 16, 32), 49
        det.last_feature_maps, det.last_orig_hw, det._last_image = {}, None, None
        p3 = np.full((1, 64, 32, 40), 2.0, np.float32)
        p4 = np.full((1, 128, 16, 20), 3.0, np.float32)
        tensors = [np.zeros((1, h, w, ch), np.float32) for h, w in G.level_shapes((256, 320)) for ch in (4, 49)]
        tensors += [p3, p4] if layout == "nchw" else [p3.transpose(0, 2, 3, 1), p4.transpose(0, 2, 3, 1)]
        calls = [0]
        det._run_outputs = lambda x: (calls.__setitem__(0, calls[0] + 1) or tensors, False)
        img = np.zeros((480, 640, 3), np.uint8)
        v1 = det.extract_features(img, np.array([[100.0, 100.0, 300.0, 260.0]]))
        v2 = det.extract_features(img, np.array([[100.0, 100.0, 300.0, 260.0]]))
        assert calls[0] == 1 and v1.shape == (1, 192) and np.allclose(v1, v2)
        assert np.allclose(v1[0, :64], 2.0) and np.allclose(v1[0, 64:], 3.0)


def test_train_head_accepts_feature_noise():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(120, 7)).astype(np.float32)
    t = (0.2 * x[:, 3]).astype(np.float32)
    m, hist = train_head(FeatureDistanceHead(3, 4), x[:100], t[:100], x[100:], t[100:],
                         max_epochs=5, patience=5, feature_noise_std=0.05)
    assert len(hist) == 5 and np.isfinite(hist[-1]["val_l1_log"])


# tests/test_train_qat.py
# Unit tests for QAT fake-quantization, neck activation hooks, camera augment, and dry-run.
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from edge_training import train_qat as TQ


def test_fake_quant_weight_per_channel_ste_gradients():
    w = torch.randn(4, 3, 3, 3, requires_grad=True)
    wq = TQ.fake_quant_weight_per_channel(w)
    assert wq.shape == w.shape
    wq.sum().backward()
    assert w.grad is not None and torch.allclose(w.grad, torch.ones_like(w))


def test_activation_fake_quant_hook_train_vs_eval():
    hook = TQ.ActivationFakeQuantHook(momentum=0.1)
    mod = torch.nn.Identity()
    x = torch.linspace(-0.5, 4.0, 20).reshape(1, 2, 2, 5).requires_grad_(True)
    mod.train()
    y_tr = hook(mod, (x,), x)
    assert y_tr.shape == x.shape and hook.r_min is not None
    y_tr.sum().backward()
    assert x.grad is not None
    mod.eval()
    x2 = torch.linspace(-0.5, 4.0, 20).reshape(1, 2, 2, 5)
    assert torch.equal(hook(mod, (x2,), x2), x2)


def test_apply_camera_augment_bounds_and_shape():
    for dt in (torch.float32, torch.float16):
        img = torch.rand(4, 3, 32, 32, dtype=dt)
        out = TQ.apply_camera_augment(img, blur_prob=1.0, exposure_prob=1.0)
        assert out.shape == img.shape and out.dtype == dt
        assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


@pytest.mark.skipif(not TQ.DEFAULT_R4A.is_file(), reason="r4a best.pt not present")
def test_attach_qat_and_dry_run(tmp_path):
    from ultralytics import YOLO

    model = YOLO(str(TQ.DEFAULT_R4A)).model.float()
    info = TQ.attach_qat(model)
    assert info["qat_conv2d"] > 0 and info["qat_act_hooks"] > 10
    model_neck = YOLO(str(TQ.DEFAULT_R4A)).model.float()
    info_neck = TQ.attach_qat(model_neck, neck_only_act=True)
    assert info_neck["qat_act_hooks"] == len(info_neck["neck_indices"])
    model.train()
    x = torch.zeros(1, 3, 320, 320)
    out = model(x)
    assert out is not None
    # Dry-run CLI check
    rc = TQ.main(["--dry-run", "--project", str(tmp_path), "--name", "qat_test_dry"])
    assert rc == 0

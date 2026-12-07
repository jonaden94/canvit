"""The block-0 q.k gain monitor (``core.backbone.vit.qk_gain``, logged by ``run()`` at every val as
``diag/block0_qk_gain``, WARNING above ``BLOCK0_QK_GAIN_WARN``). Why: canvit_claude/canvit/block0_logits/README.md
(the block-0 logit blow-up precedes the late val collapse of long distill runs by ~25-65k steps)."""
import logging
from pathlib import Path

import pytest
import torch

from canvit.core.backbone.vit import ViTBlock, qk_gain
from canvit.harness.run import BLOCK0_QK_GAIN_WARN, block0_qk_gain_report

EXP38_442368 = Path("/mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit/logs/jon_exp38_multi_retina/"
                    "exp38-multi-retina-4gpu-lr2x-s1-decay0.1x-from360k/checkpoints/step-442368.pt")


def _block(alpha: float, beta: float, gain: float) -> ViTBlock:
    """Head 1: q and k one nonzero row each, on the same head dimension, alpha * u and beta * u (u unit); else 0."""
    blk = ViTBlock(64, 4, 2.0, 1e-5)
    with torch.no_grad():
        blk.attn.qkv.weight.zero_()
        u = torch.randn(64)
        u /= u.norm()
        hd = 16
        blk.attn.qkv.weight[hd + 3] = alpha * u            # q, head 1
        blk.attn.qkv.weight[64 + hd + 3] = beta * u        # k, head 1, same head dimension (q.k pairs them)
        blk.norm1.weight.fill_(gain)
    return blk


def test_qk_gain_analytic():
    # A^T B = gain^2 * alpha * beta * u u^T: spectral norm gain^2 alpha beta, divided by sqrt(head_dim = 16).
    assert qk_gain(_block(3.0, 5.0, 1.0)) == pytest.approx(15.0 / 4, rel=1e-6)
    assert qk_gain(_block(3.0, 5.0, 2.0)) == pytest.approx(60.0 / 4, rel=1e-6)  # fp32 weights


@pytest.mark.skipif(not EXP38_442368.exists(), reason="exp38 base checkpoint not on this machine")
def test_qk_gain_of_the_exp38_base_model():
    """270,008 as measured for the record (``weights_timeline.py``, fp32 eigvals; here fp64)."""
    c = torch.load(EXP38_442368, map_location="cpu", weights_only=False, mmap=True)
    pre = "backbone.blocks.0."
    sd = {k[len(pre):]: v for k, v in c["model_state"].items() if k.startswith(pre)}
    blk = ViTBlock(768, 12, 4.0, 1e-5)
    blk.load_state_dict(sd)
    assert qk_gain(blk) == pytest.approx(270007.78, rel=1e-3)


def test_report_warns_only_above_the_threshold(caplog):
    from canvit.core import create_backbone
    holder = torch.nn.Module()
    holder.bb = create_backbone("vits16")  # found inside any wrapper by type
    caplog.set_level(logging.INFO, logger="canvit.harness.run")
    out = block0_qk_gain_report(holder, step=7)
    assert set(out) == {"diag/block0_qk_gain"} and out["diag/block0_qk_gain"] < BLOCK0_QK_GAIN_WARN
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    with torch.no_grad():
        holder.bb.blocks[0].attn.qkv.weight.mul_(1e3)  # gain x1e6
    out = block0_qk_gain_report(holder, step=8)
    assert out["diag/block0_qk_gain"] > BLOCK0_QK_GAIN_WARN
    assert [r for r in caplog.records if r.levelno == logging.WARNING and "step 8" in r.getMessage()]
    assert block0_qk_gain_report(torch.nn.Linear(2, 2), step=9) == {}  # no backbone: nothing logged


def test_report_with_a_start_warns_only_once_the_gain_has_doubled(caplog):
    """A run that starts from an already grown block 0 (exp38 step-442368: 2.7e5) must not warn at every val."""
    from canvit.core import create_backbone
    holder = torch.nn.Module()
    holder.bb = create_backbone("vits16")
    with torch.no_grad():
        holder.bb.blocks[0].attn.qkv.weight.mul_(1e3)
    caplog.set_level(logging.INFO, logger="canvit.harness.run")
    v = block0_qk_gain_report(holder, step=1)["diag/block0_qk_gain"]
    assert v > BLOCK0_QK_GAIN_WARN
    caplog.clear()
    block0_qk_gain_report(holder, step=2, start=v)          # above 1e4, but not grown since the start
    block0_qk_gain_report(holder, step=3, start=0.51 * v)   # grown 1.96x: still quiet
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    block0_qk_gain_report(holder, step=4, start=0.49 * v)   # grown 2.04x
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING] and "step 4" in caplog.records[-1].getMessage()
    caplog.clear()
    with torch.no_grad():
        holder.bb.blocks[0].attn.qkv.weight.div_(1e3)       # back below 1e4: quiet whatever the start
    block0_qk_gain_report(holder, step=5, start=1e-3)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

"""Backbone block 0 on the math SDPA kernel whenever gradients pass through it, the default since 2026-12-07.

Why (Jonathan's decision; record canvit_claude/canvit/block0_logits/README.md): in bf16 the flash backward of block
0, whose q.k logits start at ~1e5 (DINOv3) and reached ~1e9 in exp38, is badly wrong, and AdamW turns its error into
an outward push on W_q / W_k: the block-0 logit blow-up and the late val collapse of long distill runs. A 16k-step
continuation of exp38 with block 0 on math stopped the growth (+2 % vs +30 %) at equal val and speed.

What is checked here, on CPU, by the kernel each call actually dispatches to (``TorchDispatchMode``: the fused CPU
kernel is ``_scaled_dot_product_flash_attention_for_cpu``; the math path decomposes into plain ops):
  * a distill training step: block 0 never fused, blocks 1-11 always fused;
  * no gradients (eval, ``no_grad``, a frozen backbone with nothing trainable before it): every block fused, so
    validation numbers are unchanged by the new default;
  * the harness switch off (``--opts.no-block0-math-sdpa``): every block fused, the behaviour before.
"""
from contextlib import nullcontext

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from canvit.core.backbone import vit as V
from canvit.distill.loss import DistillTask
from canvit.distill.task import BoundDistillTask
from canvit.harness.rollout import run_rollout
from canvit.harness.rollout.episode import run_episode
from canvit.harness.rollout.viewpoint import ViewpointType, make_eval_viewpoints
from canvit.harness.run import _set_math_sdpa
from canvit.harness.spec import BpttSpec
from canvit.harness.tests.test_task_digests import _B, _D, _G, _IMG, _clf, _distill_model, _selector

FUSED = {"_scaled_dot_product_flash_attention_for_cpu", "_scaled_dot_product_flash_attention",
         "_scaled_dot_product_efficient_attention", "_scaled_dot_product_cudnn_attention"}


class _Ops(TorchDispatchMode):
    def __init__(self, seen: set) -> None:
        super().__init__()
        self.seen = seen

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.seen.add(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


def _spy(monkeypatch, model) -> list[tuple[int, bool]]:
    """(block index, fused kernel used) for every self-attention call of the model's backbone."""
    (bb,) = [m for m in model.modules() if isinstance(m, V.ViTBackbone)]
    for i, blk in enumerate(bb.blocks):
        blk.attn._test_idx = i
    calls: list[tuple[int, bool]] = []
    orig = V.SelfAttention._sdpa

    def spy(self, q, k, v, attn_mask=None):
        seen: set = set()
        with _Ops(seen):
            out = orig(self, q, k, v, attn_mask)
        calls.append((self._test_idx, bool(seen & FUSED)))
        return out
    monkeypatch.setattr(V.SelfAttention, "_sdpa", spy)
    return calls


def _distill_step(model) -> None:
    run_rollout(
        model=model, images=torch.randn(_B, 3, _IMG, _IMG),
        task=BoundDistillTask(DistillTask(
            scene_target=torch.randn(_B, _G * _G, _D), cls_target=torch.randn(_B, _D),
            enable_scene_patches_loss=True, enable_scene_cls_loss=True)),
        selector=_selector(foveated=True), bptt=BpttSpec(mode="chunked", chunk_size=2, horizon=3),
        branches=[ViewpointType.FULL], canvas_grid_size=_G, amp_ctx=nullcontext())


def _blocks(calls, fused: bool) -> set[int]:
    return {i for i, f in calls if f == fused}


def test_backbone_default_is_block0_only():
    model = _distill_model()
    (bb,) = [m for m in model.modules() if isinstance(m, V.ViTBackbone)]
    assert V.MATH_SDPA_BLOCKS == (0,)
    assert [b.attn.math_sdpa for b in bb.blocks] == [True] + [False] * (len(bb.blocks) - 1)
    assert V.SelfAttention(64, 4).math_sdpa is False  # a bare layer keeps the fused kernels
    keys = set(model.state_dict())
    _set_math_sdpa(model, False)
    assert set(model.state_dict()) == keys  # not a parameter, not saved


def test_distill_training_step_block0_math_rest_fused(monkeypatch):
    model = _distill_model()
    calls = _spy(monkeypatch, model)
    _distill_step(model)
    (bb,) = [m for m in model.modules() if isinstance(m, V.ViTBackbone)]
    n = len(bb.blocks)
    assert calls, "no attention call recorded"
    assert _blocks(calls, fused=False) == {0}
    assert _blocks(calls, fused=True) == set(range(1, n))


def test_switch_off_restores_fused_kernels_everywhere(monkeypatch):
    model = _distill_model()
    _set_math_sdpa(model, False)
    calls = _spy(monkeypatch, model)
    _distill_step(model)
    assert calls and _blocks(calls, fused=False) == set()


def test_no_gradients_keep_fused_kernels(monkeypatch):
    """Eval (``no_grad``) and a frozen backbone's training step: nothing passes gradients through block 0."""
    clf = _clf()
    calls = _spy(monkeypatch, clf)
    vps = make_eval_viewpoints(_B, torch.device("cpu"), n_viewpoints=3)
    images = torch.randn(_B, 3, _IMG, _IMG)
    with torch.no_grad():
        run_episode(model=clf, images=images, viewpoints=vps, canvas_grid=_G, glimpse_px=None, readout=lambda o: o)
    assert calls and _blocks(calls, fused=False) == set()
    calls.clear()
    clf.canvit.requires_grad_(False)  # probe: frozen backbone, gradients only in the head
    run_episode(model=clf, images=images, viewpoints=vps, canvas_grid=_G, glimpse_px=None, readout=lambda o: o)
    assert calls and _blocks(calls, fused=False) == set()
    calls.clear()
    clf.canvit.requires_grad_(True)  # finetune: block 0 on math
    run_episode(model=clf, images=images, viewpoints=vps, canvas_grid=_G, glimpse_px=None, readout=lambda o: o)
    assert _blocks(calls, fused=False) == {0}

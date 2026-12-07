"""``SelfAttention.math_sdpa`` routes every SDPA call of the layer that carries gradients to the math kernel, and only
those; calls without gradients keep the default kernels.

Why (``canvit.core.backbone.vit.MATH_SDPA_BLOCKS``, block 0 by default since 2026-12-07; the full-step routing test
is ``harness/tests/test_block0_math_sdpa.py``): exp38's backbone block 0 has logits ~1e9; there
the fused backwards are wrong (flash by ~1e7 in exp48-ft once block 0's AdaLN had grown, memory-efficient NaN /
~1e21; canvit_claude/canvit/search/release_v4/plan.md, sections 0 and 4). Evidence that block 0 on math fixes it is
on the real weights (exp48-ft step-4000 on an A100, ``release_v4/text_only/fix1_check-17816150.log``), not here: on
random inputs in that regime even the math kernel's gradients are ill-conditioned (a row whose two largest logits
tie within fp32 rounding gets a ~1e6x larger gradient; which rows tie changes from run to run on the same A100,
``fix1_test-17816300.log``), so a comparison with an fp64 reference cannot be a deterministic test.
"""
import torch
import torch.nn.functional as F

from canvit.core.backbone.vit import SelfAttention, ViTBlock


def _spy(monkeypatch) -> list[tuple[bool, bool, bool]]:
    """Record (flash, memory-efficient, math) enabled at every SDPA call."""
    seen: list[tuple[bool, bool, bool]] = []
    sdpa = F.scaled_dot_product_attention

    def spy(*a, **kw):
        b = torch.backends.cuda
        seen.append((b.flash_sdp_enabled(), b.mem_efficient_sdp_enabled(), b.math_sdp_enabled()))
        return sdpa(*a, **kw)
    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    return seen


def test_math_sdpa_routes_every_call_of_the_layer(monkeypatch) -> None:
    torch.manual_seed(0)
    block = ViTBlock(64, 4, 2.0, 1e-5)
    x, readers = torch.randn(2, 10, 64), torch.randn(2, 3, 64)
    key_mask = torch.ones(2, 10, dtype=torch.bool)
    key_mask[0, -2:] = False

    def calls():
        block(x, None)
        block(x, None, None, key_mask)
        block.forward_with_kv(x, None)
        block.forward_with_readers(x, None, readers)

    seen = _spy(monkeypatch)
    default = (torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled(),
               torch.backends.cuda.math_sdp_enabled())
    calls()
    assert seen == [default] * 5  # forward, masked forward, forward_with_kv, forward_with_readers (2 calls)
    seen.clear()
    block.attn.math_sdpa = True
    calls()
    assert seen == [(False, False, True)] * 5
    seen.clear()
    with torch.no_grad():  # no gradients (eval): the default kernels
        calls()
    assert seen == [default] * 5
    seen.clear()
    block.requires_grad_(False)  # frozen layer, nothing requires grad
    calls()
    assert seen == [default] * 5
    seen.clear()
    block(x.clone().requires_grad_(True), None)  # frozen layer, but gradients pass through (e.g. AdaLN upstream)
    assert seen == [(False, False, True)]
    seen.clear()
    ViTBlock(64, 4, 2.0, 1e-5)(x, None)  # another layer keeps the default kernels
    assert seen == [default]


def test_math_sdpa_is_off_by_default_on_a_bare_layer_and_not_saved() -> None:
    attn = SelfAttention(64, 4)
    assert attn.math_sdpa is False
    attn.math_sdpa = True
    assert set(attn.state_dict()) == set(SelfAttention(64, 4).state_dict())

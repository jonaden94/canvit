"""Tests for the bViT / reViT recurrent backbone option (``RecurrenceConfig``).

The property that matters most is the first one: with recurrence OFF (the default) the
model is the old model — same module tree, same state_dict keys, same numbers. The
digest tests in ``harness/tests`` guard that end to end; these check it directly.
"""

import dataclasses

import pytest
import torch

from canvit.core import CanViT, CanViTConfig, Viewpoint, create_backbone
from canvit.core.backbone import RecurrenceConfig
from canvit.core.backbone.dinov3_init import load_dinov3_weights_into_backbone
from canvit.core.backbone.recurrence import ExpertMLP, eval_depths, sample_depth
from canvit.core.backbone.vit import MLP
from canvit.core.model.base.config import rebuild_canvit_config, serialize_canvit_config
from canvit.core.model.base.impl import compute_rw_positions

GLIMPSE = 64  # vits16 -> 4x4 patches
CANVAS_GRID = 8

BVIT = RecurrenceConfig(enabled=True)
REVIT = RecurrenceConfig(enabled=True, n_experts=4)


def _model(rec: RecurrenceConfig | None, *, seed: int = 0) -> CanViT:
    torch.manual_seed(seed)
    cfg = CanViTConfig() if rec is None else CanViTConfig(recurrence=rec)
    bb = create_backbone("vits16") if rec is None else create_backbone("vits16", recurrence=rec)
    return CanViT(backbone=bb, cfg=cfg, glimpse_size_px=GLIMPSE)


def _forward(model: CanViT):
    g = torch.Generator().manual_seed(1)
    img = torch.randn(2, 3, GLIMPSE, GLIMPSE, generator=g)
    vp = Viewpoint.full_scene(batch_size=2, device=img.device)
    state = model.init_state(batch_size=2, canvas_grid_size=CANVAS_GRID)
    return model(image=img, state=state, viewpoint=vp, canvas_grid_size=CANVAS_GRID)


# --------------------------------------------------------------------------- off == old


def test_off_is_the_old_model():
    old, off = _model(None).eval(), _model(RecurrenceConfig()).eval()
    assert list(old.state_dict()) == list(off.state_dict())
    for (k, a), (_, b) in zip(old.state_dict().items(), off.state_dict().items()):
        assert torch.equal(a, b), k
    with torch.inference_mode():
        o1, o2 = _forward(old), _forward(off)
    assert torch.equal(o1.state.canvas, o2.state.canvas)
    assert torch.equal(o1.local_patches, o2.local_patches)


def test_disabled_config_ignores_its_other_fields():
    """enabled=False must win: n_experts/n_templates/step_embed are inert."""
    rec = RecurrenceConfig(enabled=False, n_experts=4, n_templates=2, step_embed=True, depth=6)
    bb = create_backbone("vits16", recurrence=rec)
    assert bb.n_blocks == 12 and len(bb.blocks) == 12
    assert bb.router is None and bb.step_embed is None
    assert all(isinstance(b.mlp, MLP) for b in bb.blocks)


# --------------------------------------------------------------------------- bViT


def test_bvit_shares_one_block():
    m = _model(BVIT)
    bb = m.backbone
    assert bb.n_blocks == 12 and len(bb.blocks) == 1 and bb.n_templates == 1
    # One ViT-S block's parameters instead of twelve.
    old = _model(None).backbone
    n = sum(p.numel() for p in bb.blocks.parameters())
    assert n * 12 == sum(p.numel() for p in old.blocks.parameters())
    # The read/write schedule is over computational depth, unchanged.
    assert (m.read_after_blocks, m.write_after_blocks) == ((1, 5, 9), (3, 7, 11))
    out = _forward(m)
    assert torch.isfinite(out.state.canvas).all()


def test_partial_sharing_and_step_embed():
    rec = RecurrenceConfig(enabled=True, n_templates=3, step_embed=True)
    m = _model(rec)
    bb = m.backbone
    assert len(bb.blocks) == 3 and bb.step_embed is not None and bb.step_embed.shape == (12, 384)
    out = _forward(m)
    (out.state.canvas.square().mean() + out.local_patches.square().mean()).backward()
    assert bb.step_embed.grad is not None and bb.step_embed.grad.abs().sum() > 0
    with pytest.raises(AssertionError, match="multiple of n_templates"):
        create_backbone("vits16", recurrence=RecurrenceConfig(enabled=True, n_templates=5))


def test_depth_override_changes_compute_not_params():
    m = _model(RecurrenceConfig(enabled=True, depth=24))
    assert m.backbone.n_blocks == 24 and len(m.backbone.blocks) == 1
    assert len(m.read_after_blocks) == 6 and m.write_after_blocks[-1] == 23
    assert torch.isfinite(_forward(m).state.canvas).all()


# --------------------------------------------------------------------------- reViT


def test_expert_mlp_with_identical_experts_equals_mlp():
    torch.manual_seed(0)
    mlp = MLP(16, 32)
    bank = ExpertMLP(16, 32, 3)
    with torch.no_grad():
        bank.w1.copy_(mlp.fc1.weight.expand(3, -1, -1))
        bank.b1.copy_(mlp.fc1.bias.expand(3, -1))
        bank.w2.copy_(mlp.fc2.weight.expand(3, -1, -1))
        bank.b2.copy_(mlp.fc2.bias.expand(3, -1))
    x = torch.randn(2, 5, 16)
    gate = torch.softmax(torch.randn(3), 0)
    torch.testing.assert_close(bank(x, gate), mlp(x))


def test_expert_mlp_merges_weights_not_outputs():
    """One-hot gate -> exactly that expert; the merge is on weights (Eq. 2-3)."""
    torch.manual_seed(0)
    bank = ExpertMLP(8, 16, 4)
    x = torch.randn(3, 8)
    for e in range(4):
        one_hot = torch.nn.functional.one_hot(torch.tensor(e), 4).float()
        ref = torch.nn.functional.linear(
            torch.nn.functional.gelu(torch.nn.functional.linear(x, bank.w1[e], bank.b1[e])),
            bank.w2[e], bank.b2[e])
        torch.testing.assert_close(bank(x, one_hot), ref)


def test_revit_init_and_gradients():
    m = _model(REVIT)
    bb = m.backbone
    assert len(bb.blocks) == 1 and isinstance(bb.blocks[0].mlp, ExpertMLP)
    g = bb.depth_gates()
    assert g is not None and g.shape == (12, 4)
    torch.testing.assert_close(g, torch.full((12, 4), 0.25))  # zero-init router -> uniform
    # Router fc1 keeps PyTorch's default init (NOT the backbone's trunc_normal + zero bias).
    assert bb.router is not None and bb.router.fc1.bias.abs().sum() > 0

    out = _forward(m)
    aux = bb.recurrence_aux_loss()
    assert aux is not None
    total, terms = aux
    assert set(terms) == {"bal", "z", "div"} and all(torch.isfinite(v) for v in terms.values())
    assert terms["bal"].item() == pytest.approx(0.0, abs=1e-6)  # uniform gates: max entropy
    (out.state.canvas.square().mean() + out.local_patches.square().mean() + total).backward()
    assert bb.router.fc2.weight.grad is not None and bb.router.fc2.weight.grad.abs().sum() > 0
    assert bb.blocks[0].mlp.w1.grad is not None
    stats = bb.recurrence_stats()
    assert stats["gate_max"] == pytest.approx(0.25) and stats["w_cos_max"] < 0.1


def test_no_aux_loss_without_experts():
    assert _model(None).backbone.recurrence_aux_loss() is None
    assert _model(BVIT).backbone.recurrence_aux_loss() is None
    assert _model(BVIT).backbone.recurrence_stats() == {}


def test_revit_with_modulated_backbone():
    """Composes with the adaLN `*_modulate` backbone (modulation is per computational step)."""
    from canvit.core.modulation import ViTModulationConfig
    cfg = CanViTConfig(vit_modulation=ViTModulationConfig(enabled=True), recurrence=REVIT)
    m = CanViT(backbone=create_backbone("vits16_modulate", recurrence=REVIT), cfg=cfg,
               glimpse_size_px=GLIMPSE)
    assert m.token_modulation is not None and len(m.token_modulation(m.patcher.patch_positions()).block) == 12
    assert torch.isfinite(_forward(m).state.canvas).all()


# --------------------------------------------------------------------------- variable depth

VDEPTH = RecurrenceConfig(enabled=True, depth=16, depth_min=4)


@pytest.mark.parametrize("k", [4, 5, 6, 7, 10, 13, 15])
def test_at_depth_equals_a_model_built_at_that_depth(k):
    """The property the whole feature rests on: running the 16-step model at K is exactly the
    K-step model with the same weights, canvas schedule included."""
    big = _model(VDEPTH).eval()
    small = _model(RecurrenceConfig(enabled=True, depth=k)).eval()
    # The K-step model has fewer read/write modules: it must get the FIRST ones.
    small.load_state_dict({n: v for n, v in big.state_dict().items() if n in small.state_dict()},
                          strict=True)
    with torch.inference_mode(), big.backbone.at_depth(k):
        a = _forward(big)
    with torch.inference_mode():
        b = _forward(small)
    assert torch.equal(a.state.canvas, b.state.canvas)
    assert torch.equal(a.local_patches, b.local_patches)
    assert big.backbone.active_depth == 16  # restored on exit


@pytest.mark.parametrize("stride", [1, 2, 3])
def test_every_smaller_depth_has_enough_canvas_modules(stride):
    reads, writes = zip(*[compute_rw_positions(k, stride) for k in range(1, 25)])
    for seq in (reads, writes):
        assert [len(x) for x in seq] == sorted(len(x) for x in seq)


def test_at_depth_guards():
    bb = create_backbone("vits16", recurrence=VDEPTH)
    with pytest.raises(AssertionError, match="share_canvas_attn"), bb.at_depth(20):
        pass
    for rec in (None, REVIT, RecurrenceConfig(enabled=True, step_embed=True),
                RecurrenceConfig(enabled=True, n_templates=2)):
        with pytest.raises(AssertionError, match="single-block"), \
                create_backbone("vits16", recurrence=rec).at_depth(8):
            pass
    with pytest.raises(AssertionError, match="variable depth"):
        RecurrenceConfig(enabled=True, n_experts=4, depth_min=4)
    with pytest.raises(AssertionError, match="depth_min"):
        create_backbone("vits16", recurrence=RecurrenceConfig(enabled=True, depth_min=12))
    with pytest.raises(AssertionError, match="_modulate"):
        create_backbone("vits16_modulate", recurrence=RecurrenceConfig(enabled=True, time_cond=True))


def test_at_depth_restores_after_an_exception():
    bb = create_backbone("vits16", recurrence=VDEPTH)
    with pytest.raises(RuntimeError), bb.at_depth(5):
        raise RuntimeError
    assert bb.active_depth == 16


def test_time_gates_are_identity_at_init_then_learn():
    plain = _model(VDEPTH).eval()
    gated = _model(dataclasses.replace(VDEPTH, time_cond=True)).eval()
    missing, unexpected = gated.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("backbone.time_gates.") for k in missing)
    for k in (4, 9, 16):
        with torch.inference_mode(), plain.backbone.at_depth(k), gated.backbone.at_depth(k):
            assert torch.equal(_forward(plain).state.canvas, _forward(gated).state.canvas)
            assert gated.backbone.time_scales().shape == (k, 3, 384)
    assert gated.backbone.recurrence_stats() == {
        "time_attn_maxdev": 0.0, "time_mlp_maxdev": 0.0, "time_out_maxdev": 0.0}

    torch.nn.init.normal_(gated.backbone.time_gates.fc2.weight, std=0.1)
    s4, s16 = gated.backbone.time_gates(4), gated.backbone.time_gates(16)
    assert not torch.allclose(s4[3], s16[3])  # step 4 of 4 is not step 4 of 16
    out = _forward(gated)
    (out.state.canvas.square().mean() + out.local_patches.square().mean()).backward()
    assert all(p.grad.abs().sum() > 0 for p in gated.backbone.time_gates.parameters())


def test_shared_canvas_attention_runs_beyond_the_trained_depth():
    m = _model(dataclasses.replace(VDEPTH, share_canvas_attn=True)).eval()
    assert len(m.canvas_read) == len(m.canvas_write) == 1
    assert len(_model(VDEPTH).canvas_write) == 4
    for k in (4, 16, 24):
        with torch.inference_mode(), m.backbone.at_depth(k):
            assert torch.isfinite(_forward(m).state.canvas).all()


def test_sample_depth():
    ks = [sample_depth(VDEPTH, 16, seed=3, step=s) for s in range(20000)]
    assert set(ks) == set(range(4, 17))
    assert sum(ks) / len(ks) == pytest.approx(12.0, abs=0.1)  # 4 + 2/3 * 12
    assert ks == [sample_depth(VDEPTH, 16, seed=3, step=s) for s in range(20000)]
    uni = dataclasses.replace(VDEPTH, depth_sampler="uniform")
    us = [sample_depth(uni, 16, seed=3, step=s) for s in range(20000)]
    assert set(us) == set(range(4, 17)) and sum(us) / len(us) == pytest.approx(10.0, abs=0.1)
    assert sample_depth(BVIT, 12, seed=0, step=7) == 12  # fixed depth
    assert sample_depth(VDEPTH, 16, seed=3, step=5, branch=1, glimpse=4) == ks[5]  # one K per rollout


def test_sample_depth_per_glimpse():
    rec = dataclasses.replace(VDEPTH, depth_per_glimpse=True)
    ks = torch.tensor([[sample_depth(rec, 16, seed=3, step=s, branch=b, glimpse=t)
                        for b in range(2) for t in range(3)] for s in range(8000)]).float()
    assert ks.min() == 4 and ks.max() == 16
    assert ks.mean(0).sub(12).abs().max() < 0.15  # the same distribution for every glimpse
    corr = torch.corrcoef(ks.T) - torch.eye(6)  # between glimpses and branches: none
    assert corr.abs().max() < 0.05
    assert abs(torch.corrcoef(torch.stack([ks[:-1, 0], ks[1:, 0]]))[0, 1]) < 0.05  # between steps
    with pytest.raises(AssertionError, match="depth_per_glimpse"):
        RecurrenceConfig(enabled=True, depth_per_glimpse=True)


def test_eval_depths():
    assert eval_depths(BVIT, 12) == []
    assert eval_depths(VDEPTH, 16) == [4, 8, 12]
    assert eval_depths(dataclasses.replace(VDEPTH, depth_min=6), 16) == [6, 8, 12]
    assert eval_depths(dataclasses.replace(VDEPTH, share_canvas_attn=True), 16) == [4, 8, 12, 20, 24]


def test_config_from_before_variable_depth_loads_as_fixed_depth():
    """exp48's checkpoints carry a recurrence dict without the new fields."""
    d = serialize_canvit_config(CanViTConfig(recurrence=BVIT))
    for f in ("depth_min", "depth_sampler", "time_cond", "time_hidden", "time_freq_dim",
              "share_canvas_attn", "depth_per_glimpse"):
        del d["recurrence"][f]
    assert rebuild_canvit_config(d).recurrence == BVIT


# --------------------------------------------------------------------------- plumbing


def test_backbone_and_config_must_agree():
    with pytest.raises(AssertionError, match="recurrence"):
        CanViT(backbone=create_backbone("vits16"), cfg=CanViTConfig(recurrence=BVIT))
    with pytest.raises(AssertionError, match="recurrence"):
        CanViT(backbone=create_backbone("vits16", recurrence=BVIT), cfg=CanViTConfig())


@pytest.mark.parametrize("rec", [RecurrenceConfig(), BVIT, REVIT,
                                 RecurrenceConfig(enabled=True, n_templates=2, depth=8),
                                 RecurrenceConfig(enabled=True, depth=16, depth_min=4,
                                                  depth_sampler="uniform", time_cond=True,
                                                  share_canvas_attn=True)])
def test_config_roundtrip(rec):
    cfg = CanViTConfig(recurrence=rec)
    assert rebuild_canvit_config(serialize_canvit_config(cfg)).recurrence == rec
    import dacite
    assert dacite.from_dict(CanViTConfig, dataclasses.asdict(cfg)).recurrence == rec


def test_old_config_without_field_loads_as_off():
    d = serialize_canvit_config(CanViTConfig())
    del d["recurrence"]
    assert rebuild_canvit_config(d).recurrence == RecurrenceConfig()


def test_state_dict_roundtrip_into_rebuilt_model():
    src = _model(REVIT, seed=0)
    cfg = rebuild_canvit_config(serialize_canvit_config(src.cfg))
    dst = CanViT(backbone=create_backbone("vits16", recurrence=cfg.recurrence), cfg=cfg,
                 glimpse_size_px=GLIMPSE)
    dst.load_state_dict(src.state_dict(), strict=True)
    with torch.inference_mode():
        assert torch.equal(_forward(src.eval()).state.canvas, _forward(dst.eval()).state.canvas)
    # ...and a recurrent checkpoint does NOT load into a standard model (strict).
    with pytest.raises(RuntimeError):
        _model(None).load_state_dict(src.state_dict(), strict=True)


def test_dinov3_init_refuses_recurrent_backbone():
    with pytest.raises(ValueError, match="recurrent"):
        load_dinov3_weights_into_backbone(create_backbone("vits16", recurrence=BVIT), torch.nn.Linear(1, 1))

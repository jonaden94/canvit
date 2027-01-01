"""Row 50 (2026-12-29): a search policy started from a gaze head (``search.task.load_gaze_head``). The gaze head carries
the search scorer's FiLM layers, fed a zero cue; the policy's cue input (``prompt_cond``) starts at zero and the cosine
map's gate at 0, so at step 0 the policy scores exactly like the head, and both cue inputs still learn. Plus: the
history input next to the task map (canvas, map, history), and the gaze head without its centre-bias term."""

from __future__ import annotations

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from canvit.core.policy.features import HISTORY, HISTORY_CHANNELS, TASK_MAP, history_maps
from canvit.gaze.model import GazeHead
from canvit.harness.config import FoveatedScaleConfig
from canvit.harness.rollout.viewpoint import ViewpointType
from canvit.harness.tests.test_efference_copy import _G, _selector
from canvit.search.task import freeze_policy_cue, load_gaze_head

_CPU = torch.device("cpu")
_D, _COND, _EMBED = 8, 16, 12  # canvas dim, cue width, prompt vector width


@pytest.fixture(autouse=True)
def _no_encoder(monkeypatch):  # the fake model below cannot be featurized; these tests never encode a state
    monkeypatch.setattr("canvit.harness.policy.build.StateEncoder", lambda *a, **k: None)


def _policy(task_map=True, history=True):
    """A search policy as ``SearchRunTask.build_policy`` builds it: FiLM-conditioned, + ``prompt_cond``."""
    from canvit.harness.policy import build_policy
    from canvit.harness.tests.test_saccade_cost import _rl
    canvit = SimpleNamespace(cfg=SimpleNamespace(canvas_dim=_D, n_policy_tokens=0, patcher_name="foveated"))
    rl = replace(_rl(), policy_levels=3, history=history)
    jp = build_policy(canvit=canvit, rl=rl, feature_groups=("ln_feat",), device=_CPU, canvas_grid=_G,
                      min_viewpoint_scale=0.05, foveated_scale=FoveatedScaleConfig(mode="fixed", fixed_scale=2.0),
                      generator=torch.Generator().manual_seed(0), encode_model=None, scorer_input_norm="none",
                      film_cond_dim=_COND, task_map=task_map)
    jp.scorer.add_module("prompt_cond", nn.Linear(_EMBED, _COND))
    return rl, jp


def _head(rl, **kw):
    return GazeHead(feature_dim=_D, history=True, width=rl.width, block_layers=rl.block_layers,
                    levels=rl.policy_levels, film_cond_dim=_COND, **({"centre_bias": False} | kw))


def _payload(head):
    kw = {"history": True, "width": 0, "block_layers": 0, "levels": 0, "film_cond_dim": _COND}
    if not isinstance(head.prior_weight, nn.Parameter):
        kw["centre_bias"] = False
    return {"metadata": {"task": "gaze"}, "model_config": {"head_kw": kw},
            "model_state": {f"head.{k}": v for k, v in head.state_dict().items()}}


def _trained(head):
    torch.manual_seed(3)
    with torch.no_grad():  # every weight moved, incl. FiLM's zero-initialised last layers: the load is visible
        for p in head.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    return head


def test_gaze_head_without_centre_bias_term_and_with_film():
    rl, _ = _policy()
    head = _head(rl)
    assert head.prior_weight.item() == 0.0 and not isinstance(head.prior_weight, nn.Parameter)
    assert all(p is not head.prior_weight for p in head.parameters())  # not trained
    feats, past, prior = torch.randn(2, _D, _G, _G), torch.rand(2, 3, 2) * 2 - 1, torch.randn(2, _G * _G)
    x = torch.cat([feats, history_maps(past)], 1)
    with torch.no_grad():
        assert torch.equal(head(feats, past, prior), head.scorer(x, cond=torch.zeros(2, _COND)).flatten(1))
    assert isinstance(_head(rl, centre_bias=True).prior_weight, nn.Parameter)


def test_identity_film_is_not_no_film():
    """Why the gaze head needs the FiLM layers: identity FiLM still GroupNorms every stage."""
    rl, _ = _policy()
    torch.manual_seed(0)
    plain = GazeHead(feature_dim=_D, history=True, width=rl.width, block_layers=rl.block_layers, levels=rl.policy_levels)
    film = _head(rl)
    film.scorer.load_state_dict(plain.scorer.state_dict() | {k: v for k, v in film.scorer.state_dict().items()
                                                             if k.startswith("film_")})
    feats, past, prior = torch.randn(2, _D, _G, _G), torch.rand(2, 3, 2) * 2 - 1, torch.zeros(2, _G * _G)
    with torch.no_grad():
        assert not torch.allclose(plain(feats, past, prior), film(feats, past, prior), atol=1e-3)


def test_search_policy_from_a_gaze_head_scores_like_it_at_step_0_and_its_cue_inputs_learn():
    rl, jp = _policy()
    groups = jp.scorer.frontend.groups
    assert groups == ("ln_feat", TASK_MAP, HISTORY)
    head = _trained(_head(rl))
    load_gaze_head(jp.scorer, _payload(head), source="test")
    assert jp.scorer.prompt_cond.weight.abs().sum() == 0 and jp.scorer.prompt_cond.bias.abs().sum() == 0
    assert jp.scorer.frontend.gate[1].item() == 0.0  # the map's group switched off
    feats, past = torch.randn(2, _D, _G, _G), torch.rand(2, 4, 2) * 2 - 1
    cmap, vec = torch.randn(2, 1, _G, _G), torch.randn(2, _EMBED)
    x = torch.cat([feats, cmap, history_maps(past)], 1)  # the selector's order: canvas, map, history
    with torch.no_grad():
        want = head(feats, past, torch.zeros(2, _G * _G))
    got = jp.scorer(x, cond=jp.scorer.prompt_cond(vec)).flatten(1)
    assert torch.allclose(got, want, atol=1e-6)
    got.log_softmax(-1)[:, 5].sum().backward()
    assert jp.scorer.prompt_cond.weight.grad.abs().sum() > 0  # the cue starts at 0 but learns
    assert jp.scorer.frontend.gate.grad[1].abs() > 0  # so does the map's gate
    with torch.no_grad():  # the equality needs both zero starts: a live cue or an open map gate break it
        assert not torch.allclose(jp.scorer(x, cond=torch.randn(2, _COND)).flatten(1), want, atol=1e-3)
        jp.scorer.frontend.gate[1] = 1.0
        assert not torch.allclose(jp.scorer(x, cond=jp.scorer.prompt_cond(vec)).flatten(1), want, atol=1e-3)


def test_frozen_cue_inputs_stay_at_zero_under_adamw_while_the_rest_learns():
    rl, jp = _policy()
    load_gaze_head(jp.scorer, _payload(_trained(_head(rl))), source="test")
    freeze_policy_cue(jp.scorer)
    gate0 = jp.scorer.frontend.gate.detach().clone()
    other = {k: v.detach().clone() for k, v in jp.scorer.named_parameters() if not k.startswith("prompt_cond.")}
    opt = torch.optim.AdamW(jp.scorer.parameters(), lr=1e-2, weight_decay=0.1)
    feats, past = torch.randn(2, _D, _G, _G), torch.rand(2, 4, 2) * 2 - 1
    x = torch.cat([feats, torch.randn(2, 1, _G, _G), history_maps(past)], 1)
    for _ in range(3):
        opt.zero_grad()
        jp.scorer(x, cond=jp.scorer.prompt_cond(torch.randn(2, _EMBED))).flatten(1).log_softmax(-1)[:, 5].sum().backward()
        opt.step()
    assert jp.scorer.prompt_cond.weight.abs().sum() == 0 and jp.scorer.prompt_cond.bias.abs().sum() == 0
    gate = jp.scorer.frontend.gate.detach()
    assert gate[1].item() == 0.0 and not torch.equal(gate[[0, 2]], gate0[[0, 2]])  # map gate held, the others learn
    assert any(not torch.equal(p.detach(), other[k]) for k, p in jp.scorer.named_parameters() if k in other)


def test_kl_to_the_gaze_head_scores_the_same_input_and_adds_beta_kl_to_the_policy_loss():
    rl, jp = _policy()
    load_gaze_head(jp.scorer, _payload(_trained(_head(rl))), source="test")
    sel = jp.policy_selector
    sel.kl_ref = copy.deepcopy(jp.scorer).requires_grad_(False).eval()
    feats, vec = torch.randn(2, _D, _G, _G), torch.randn(2, _EMBED)
    sel.encoder = lambda state: feats
    ctx = sel.start_rollout(t0_type=ViewpointType.FULL, batch_size=2, device=_CPU)
    ctx.task_map = lambda state: torch.randn(2, _G, _G)
    ctx.cond = lambda: jp.scorer.prompt_cond(vec)
    sel.select(vp_type=ViewpointType.FULL, ctx=ctx, t=0, batch_size=2, device=_CPU, state=None)
    with torch.no_grad():  # evaluation: no reference forward
        sel.select(vp_type=ViewpointType.RANDOM, ctx=ctx, t=1, batch_size=2, device=_CPU, state=None)
    assert "ref_scores" not in sel.last_aux
    sel.select(vp_type=ViewpointType.RANDOM, ctx=ctx, t=2, batch_size=2, device=_CPU, state=None)
    aux = sel.last_aux
    assert torch.allclose(aux["ref_scores"], aux["scores"].detach(), atol=1e-6)  # at the start policy = head
    ref = aux["ref_scores"] + torch.randn_like(aux["ref_scores"])  # a moved policy
    sel.last_aux = None  # holds graph tensors, which deepcopy refuses
    with_kl, without = copy.deepcopy(jp), copy.deepcopy(jp)  # same reward normaliser state for both calls
    with_kl.kl_beta = 0.5
    reward = torch.randn(2)
    la = with_kl.glimpse_loss(depth=2, scores=aux["scores"], flat_idx=aux["flat_idx"], reward=reward, ref_scores=ref)
    lb = without.glimpse_loss(depth=2, scores=aux["scores"], flat_idx=aux["flat_idx"], reward=reward, ref_scores=ref)
    logp_ref = ref.log_softmax(1)
    kl = (logp_ref.exp() * (logp_ref - aux["scores"].log_softmax(1))).sum(1).mean()
    assert torch.allclose(la - lb, jp.rl_weight * 0.5 * kl, atol=1e-5)  # kl_beta 0 (default): no term
    with_kl.end_rollout()
    assert torch.allclose(with_kl.last_step["kl_to_ref"], kl.detach(), atol=1e-5)


def test_search_policy_without_task_map_takes_the_head_too():
    rl, jp = _policy(task_map=False)
    head = _trained(_head(rl))
    load_gaze_head(jp.scorer, _payload(head), source="test")
    feats, past = torch.randn(2, _D, _G, _G), torch.rand(2, 2, 2) * 2 - 1
    with torch.no_grad():
        got = jp.scorer(torch.cat([feats, history_maps(past)], 1), cond=jp.scorer.prompt_cond(torch.randn(2, _EMBED)))
        assert torch.allclose(got.flatten(1), head(feats, past, torch.zeros(2, _G * _G)), atol=1e-6)


def test_load_refuses_heads_that_do_not_fit():
    rl, jp = _policy()
    with pytest.raises(ValueError, match="centre-bias"):
        load_gaze_head(jp.scorer, _payload(_head(rl, centre_bias=True)), source="t")
    wide = GazeHead(feature_dim=_D, history=True, width=rl.width * 2, block_layers=rl.block_layers,
                    levels=rl.policy_levels, film_cond_dim=_COND, centre_bias=False)
    with pytest.raises(ValueError, match="shapes differ"):
        load_gaze_head(jp.scorer, _payload(wide), source="t")
    no_film = GazeHead(feature_dim=_D, history=True, width=rl.width, block_layers=rl.block_layers,
                       levels=rl.policy_levels, centre_bias=False)
    with pytest.raises(ValueError, match="not built like this policy"):
        load_gaze_head(jp.scorer, _payload(no_film), source="t")
    _, jp_nohist = _policy(history=False)
    with pytest.raises(ValueError, match="rl.history"):
        load_gaze_head(jp_nohist.scorer, _payload(_head(rl)), source="t")
    with pytest.raises(ValueError, match="not a gaze checkpoint"):
        load_gaze_head(jp.scorer, _payload(_head(rl)) | {"metadata": {"task": "search"}}, source="t")


def test_selector_appends_the_map_then_the_history():
    first, second = 5 * _G + 7, 20 * _G + 3
    sel = _selector([first, second], task_map=True, history=True)
    ctx = sel.start_rollout(t0_type=ViewpointType.FULL, batch_size=2, device=_CPU)
    cmap = torch.randn(2, _G, _G)
    ctx.task_map = lambda state: cmap
    sel.select(vp_type=ViewpointType.FULL, ctx=ctx, t=0, batch_size=2, device=_CPU, state=None)
    for t in (1, 2):
        sel.select(vp_type=ViewpointType.RANDOM, ctx=ctx, t=t, batch_size=2, device=_CPU, state=None)
    full, flat = torch.zeros(2, 2), sel.vp_flat
    for f, past in zip(sel.net.seen, ([full], [full, flat[[first] * 2, :2]])):
        assert f.shape[1] == 3 + 1 + HISTORY_CHANNELS
        assert torch.equal(f[:, 3], cmap)
        assert torch.allclose(f[:, 4:], history_maps(torch.stack(past, 1).flip(-1)))
    # a caller outside the rollout (figures) hands the centres itself and gets the same input
    explicit = sel.scorer_input(torch.zeros(2, 3, _G, _G), None, cmap, past=sel.past_centres(2))
    assert torch.allclose(explicit[:, 4:], history_maps(sel.past_centres(2).flip(-1)))

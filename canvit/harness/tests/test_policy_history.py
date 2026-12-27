"""An RL policy built like the gaze head (``JointPolicyConfig.history``, row 48, 2026-12-27): its scorer reads the gaze
head's fixation history of its own glimpses, has exactly the gaze scorer's weights, and a gaze head that takes them
all (``GazeHead.load_policy_full``) scores like the policy. Plus distill's ``--cfg.retina`` hook."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from canvit.core.patcher.foveated import fix_backbone_retina
from canvit.core.policy.features import HISTORY_CHANNELS, history_maps
from canvit.gaze.model import GazeHead
from canvit.harness.config import FoveatedScaleConfig
from canvit.harness.rollout.viewpoint import ViewpointType
from canvit.harness.tests.test_efference_copy import _G, _rollout, _selector

_CPU = torch.device("cpu")


def _xy(centres):  # selector centres (cy, cx) -> the gaze head's (x, y)
    return torch.stack(centres, 1).flip(-1)


def test_history_input_shows_every_glimpse_so_far_and_note_fixation_replaces_the_pick():
    first, second = 5 * _G + 7, 20 * _G + 3
    sel = _selector([first, second, 0], history=True)
    _rollout(sel, 4)  # t0 FULL (scene centre) + 3 policy glimpses
    seen, flat = sel.net.seen, sel.vp_flat
    assert all(f.shape[1] == 3 + HISTORY_CHANNELS for f in seen)
    assert seen[0][:, :3].abs().sum() == 0  # the canvas groups are untouched
    full = torch.zeros(2, 2)
    expected = [[full], [full, flat[[first] * 2, :2]], [full, flat[[first] * 2, :2], flat[[second] * 2, :2]]]
    for f, past in zip(seen, expected):
        assert torch.allclose(f[:, 3:], history_maps(_xy(past)))
    # teacher forcing: the fixation actually taken replaces the policy's pick in the history
    sel.net.picks = [1, 2]
    ctx = sel.start_rollout(t0_type=ViewpointType.FULL, batch_size=2, device=_CPU)
    sel.select(vp_type=ViewpointType.FULL, ctx=ctx, t=0, batch_size=2, device=_CPU, state=None)
    sel.select(vp_type=ViewpointType.RANDOM, ctx=ctx, t=1, batch_size=2, device=_CPU, state=None)
    forced = torch.tensor([[0.5, -0.5], [-0.25, 0.75]])
    sel.note_fixation(forced)
    sel.select(vp_type=ViewpointType.RANDOM, ctx=ctx, t=2, batch_size=2, device=_CPU, state=None)
    assert torch.allclose(sel.net.seen[-1][:, 3:], history_maps(_xy([full, forced])))  # a new rollout starts empty
    assert replace(sel)._past == []  # a deploy copy starts empty


@pytest.fixture(autouse=True)
def _no_encoder(monkeypatch):  # the fake model below cannot be featurized; these tests never encode a state
    monkeypatch.setattr("canvit.harness.policy.build.StateEncoder", lambda *a, **k: None)


def _build(**kw):
    from canvit.harness.policy import build_policy
    from canvit.harness.tests.test_saccade_cost import _rl
    canvit = SimpleNamespace(cfg=SimpleNamespace(canvas_dim=8, n_policy_tokens=0, patcher_name="foveated"))
    rl = replace(_rl(), policy_levels=3, **kw)
    return rl, build_policy(canvit=canvit, rl=rl, feature_groups=("ln_feat",), device=_CPU, canvas_grid=_G,
                            min_viewpoint_scale=0.05, foveated_scale=FoveatedScaleConfig(mode="fixed", fixed_scale=2.0),
                            generator=torch.Generator().manual_seed(0), encode_model=None, scorer_input_norm="none")


def test_a_gaze_head_takes_every_weight_of_a_history_policy_and_scores_like_it():
    rl, jp = _build(history=True)
    assert jp.policy_selector.history
    head = GazeHead(feature_dim=8, history=True, width=rl.width, block_layers=rl.block_layers, levels=rl.policy_levels)
    own, pol = head.scorer.state_dict(), jp.scorer.state_dict()
    assert set(own) == set(pol) and all(own[k].shape == pol[k].shape for k in own)
    torch.manual_seed(3)
    with torch.no_grad():  # the policy's weights differ from a fresh head's, so the load is visible
        for p in jp.scorer.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    head.load_policy_full(jp.scorer.state_dict())
    assert all(torch.equal(head.scorer.state_dict()[k], v) for k, v in jp.scorer.state_dict().items())
    assert head.score_scale.item() == 1.0
    head.eval(), jp.scorer.eval()
    feats, past = torch.randn(2, 8, _G, _G), torch.rand(2, 3, 2) * 2 - 1
    with torch.no_grad():
        mine = head(feats, past, torch.zeros(2, _G * _G))
        theirs = jp.scorer(torch.cat([feats, history_maps(past)], 1)).flatten(1)
    assert torch.allclose(mine, theirs)


def test_full_load_refuses_a_policy_without_the_history():
    rl, jp = _build()
    head = GazeHead(feature_dim=8, history=True, width=rl.width, block_layers=rl.block_layers, levels=rl.policy_levels)
    with pytest.raises(ValueError, match="not built like this head"):
        head.load_policy_full(jp.scorer.state_dict())


def test_history_goes_alone():
    with pytest.raises(ValueError, match="history"):
        _build(history=True, efference_copy=True)


def test_fix_backbone_retina_takes_distills_model_too():
    fixed = []
    patcher = SimpleNamespace(n_retinas=2, retina_names=["a", "b"], fix_retina=fixed.append)
    fix_backbone_retina(SimpleNamespace(patcher=patcher), "b", "x")  # distill: the patcher on the model
    fix_backbone_retina(SimpleNamespace(canvit=SimpleNamespace(patcher=patcher)), "a", "x")  # downstream tasks
    assert fixed == [1, 0]
    with pytest.raises(ValueError, match="choose one retina"):
        fix_backbone_retina(SimpleNamespace(patcher=patcher), "c", "x")

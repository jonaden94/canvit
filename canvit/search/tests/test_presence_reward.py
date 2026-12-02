"""``--rl.presence-reward``: the change of p(correct present/absent answer) as a policy reward on all trials.
Tiny foveated ViT-S on the synthetic COCO-Search18 from conftest, CPU.

Written by Claude (AI, Claude Opus 5.5), 2026-12-01."""

import math

import pytest
import torch

from canvit.harness.policy.rl import RunningNorm
from canvit.search.task import BoundSearchTask

from .test_search_task import _cfg, _rl, _run, _TinyTask

KW = {"reward": "difference", "reward_center": "running_mean", "reward_scale": "running_std"}
CPU = torch.device("cpu")


def _built(root, **rl):
    task = _TinyTask(_cfg(root, supervise="every"), rl=_rl(**KW, **rl))
    model, _ = task.build_model(CPU)
    joint = task.build_policy(model, device=CPU, canvas_grid=32, generator=torch.Generator().manual_seed(0))
    return task, model, joint


def _z(x):  # the first batch of a fresh EMA: its own mean and std, whatever the momentum
    return RunningNorm(momentum=0.99, device=CPU).normalize(x)


PRESENT = torch.tensor([True, False, True, False, True])
HEAT = torch.tensor([0.1, 77.0, -0.3, -55.0, 0.6])  # absent rows: garbage that must not matter
DP = torch.tensor([0.2, -0.1, 0.05, 0.3, -0.2])


def test_p_correct_is_the_probability_of_the_right_answer(fake_cs18):
    root, _ = fake_cs18
    task, model, _ = _built(root, presence_reward="add")
    boxes = torch.tensor([[[-0.1, -0.1, 0.1, 0.1]], [[float("nan")] * 4]])
    targets, present = torch.tensor([0, 1]), torch.tensor([True, False])
    bound = BoundSearchTask(model=model, targets=targets, boxes=boxes, canvas_grid=32, cfg=task.cfg, present=present)
    readout = torch.randn(2, 32, 32, model.canvit.canvas_dim)
    p = torch.sigmoid(model.head(readout, targets)[1])
    got = bound.p_correct(readout)
    assert torch.allclose(got, torch.stack([p[0], 1 - p[1]])) and not got.requires_grad
    lg = bound.logit_correct(readout)
    assert torch.allclose(lg, torch.logit(got.double()).float(), atol=1e-4) and not lg.requires_grad


def test_add_averages_the_two_standardised_rewards_per_group(fake_cs18):
    _, _, joint = _built(fake_cs18[0], presence_reward="add")
    out = joint._presence_target(1, HEAT, PRESENT, DP)
    assert torch.allclose(out[PRESENT], (_z(DP[PRESENT]) + _z(HEAT[PRESENT])) / math.sqrt(2))
    assert torch.allclose(out[~PRESENT], _z(DP[~PRESENT]))
    stats = joint._rollout_presence[-1]
    assert torch.allclose(stats["heatmap_reward_sd"], HEAT[PRESENT].std())
    assert torch.allclose(stats["presence_reward_sd_absent"], DP[~PRESENT].std())


def test_only_ignores_the_heatmap_reward(fake_cs18):
    _, _, joint = _built(fake_cs18[0], presence_reward="only")
    out = joint._presence_target(1, HEAT, PRESENT, DP)
    assert torch.allclose(out[PRESENT], _z(DP[PRESENT])) and torch.allclose(out[~PRESENT], _z(DP[~PRESENT]))
    assert not joint.running  # the heatmap normaliser is never touched


@pytest.mark.parametrize("mode", ["only", "add"])
def test_groups_and_depths_are_standardised_separately(fake_cs18, mode):
    def target(dp, depth=1):
        _, _, joint = _built(fake_cs18[0], presence_reward=mode)
        joint._presence_target(2, HEAT, PRESENT, 10 * DP)  # another depth must not matter
        return joint._presence_target(depth, HEAT, PRESENT, dp)
    a = target(DP)
    b = target(torch.where(PRESENT, DP, 5 * DP + 1))
    assert torch.equal(a[PRESENT], b[PRESENT])


def test_absent_trials_get_a_policy_gradient_only_with_the_presence_reward(fake_cs18):
    def grad(mode, dp):
        _, _, joint = _built(fake_cs18[0], presence_reward=mode)
        scores = torch.randn(5, 1024, generator=torch.Generator().manual_seed(1)).requires_grad_()
        kw = {} if mode == "none" else {"presence_delta": dp}
        joint.glimpse_loss(depth=1, scores=scores, flat_idx=torch.arange(5), reward=HEAT, mask=PRESENT, **kw).backward()
        return scores.grad[~PRESENT]
    idx = torch.tensor([1, 3])
    for mode in ("only", "add"):
        g = grad(mode, DP)  # the taken cell's gradient: rewarded (0.3) up, punished (-0.1) down
        assert g[1, idx[1]] < -0.01 and g[0, idx[0]] > 0.01
    assert grad("none", DP)[[0, 1], idx].abs().max() < 1e-3  # entropy only


@pytest.mark.parametrize("mode", ["only", "add"])
@pytest.mark.parametrize("form, fn", [("p", "p_correct"), ("logit", "logit_correct")])
def test_trains_end_to_end_with_the_measured_changes(fake_cs18, mode, form, fn, monkeypatch):
    ps, deltas = [], []
    orig_p = getattr(BoundSearchTask, fn)
    monkeypatch.setattr(BoundSearchTask, fn, lambda self, r: ps.append(orig_p(self, r)) or ps[-1])
    task = _TinyTask(_cfg(fake_cs18[0], supervise="every"), rl=_rl(**KW, presence_reward=mode, presence_reward_form=form))
    orig_build = task.build_policy

    def build(*a, **k):
        jp = orig_build(*a, **k)
        orig = jp._presence_target
        jp._presence_target = lambda d, r, m, dp: deltas.append((d, dp)) or orig(d, r, m, dp)
        return jp
    task.build_policy = build
    last = _run(task, n_steps=2)
    assert torch.isfinite(torch.tensor(last["total_loss"]))
    assert [d for d, _ in deltas] == [1, 2, 1, 2] and len(ps) == 6  # 2 steps x 3 glimpses
    for s in range(2):
        for t in (1, 2):
            assert torch.equal(deltas[2 * s + t - 1][1], ps[3 * s + t] - ps[3 * s + t - 1])
    assert any(k.startswith("presence_reward") for k in task._joint.last_step) or \
        task._bound.present.sum() in (0, 1, 2)  # batch of 2: a group of 1 has no SD
    assert task._joint.running_presence


def test_checkpoint_round_trip_and_off_by_default(fake_cs18):
    _, _, a = _built(fake_cs18[0], presence_reward="add")
    a._presence_target(1, HEAT, PRESENT, DP)
    sd = a.state_dict()
    _, _, b = _built(fake_cs18[0], presence_reward="add")
    b.load_state_dict(sd)
    assert torch.equal(a._presence_target(1, HEAT, PRESENT, DP), b._presence_target(1, HEAT, PRESENT, DP))
    _, _, off = _built(fake_cs18[0])
    assert off.presence_reward == "none" and "running_presence" not in off.state_dict()


@pytest.mark.parametrize("kw, match", [
    ({"objective": "qreg", "entropy_alpha_init": None, "entropy_alpha_min": None, "entropy_alpha_max": None,
      "entropy_update": "per_glimpse"}, "objective='pg'"),
    ({"reward": "terminal"}, "per-glimpse"),
    ({"reward_center": "batch_mean", "reward_scale": "batch_std"}, "running_mean"),
    ({"presence_reward": "none", "presence_reward_form": "logit"}, "presence_reward_form"),
    ({"saccade_cost": "log", "saccade_cost_weight": 0.1}, "saccade cost"),
])
def test_incoherent_combinations_are_refused(fake_cs18, kw, match):
    task = _TinyTask(_cfg(fake_cs18[0], supervise="every"), rl=_rl(**{**KW, "presence_reward": "add", **kw}))
    model, _ = task.build_model(CPU)
    with pytest.raises(ValueError, match=match):
        task.build_policy(model, device=CPU, canvas_grid=32, generator=torch.Generator())


def test_needs_absent_trials(fake_cs18):
    task = _TinyTask(_cfg(fake_cs18[0], supervise="every", condition="tp"), rl=_rl(**KW, presence_reward="add"))
    model, _ = task.build_model(CPU)
    with pytest.raises(ValueError, match="condition both"):
        task.build_policy(model, device=CPU, canvas_grid=32, generator=torch.Generator())

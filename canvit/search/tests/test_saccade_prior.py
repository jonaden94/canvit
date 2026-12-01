"""The saccade-length prior (``harness/policy/saccade_prior.py``): the distribution it gives, the price step that
holds the average, the policy that starts AT the prior, and a tiny training run with validation statistics."""

import json

import pytest
import torch

from canvit.core.policy import fixation_candidates
from canvit.harness.policy.saccade_prior import SaccadePrior, human_counts

from .test_search_task import _cfg, _rl, _TinyTask

PRIOR = {"saccade_prior": "human", "efference_copy": True, "entropy_target": 4.0, "entropy_alpha_min": 1e-3,
         "reward": "fractional", "reward_center": "running_mean", "reward_scale": "running_std"}


def _prior(lr=0.0):
    return SaccadePrior(vp_flat=fixation_candidates(32).reshape(-1, 3), lr=lr, device=torch.device("cpu"))


def test_the_prior_is_normalised_and_gives_the_human_length_shares_from_the_centre():
    p = _prior()
    c = torch.zeros(1, 2)
    lp = p.log_prior(c, 1)
    assert torch.allclose(lp.exp().sum(1), torch.ones(1), atol=1e-5)
    use = p.usage(lp.exp(), c)[0]
    reachable = torch.zeros(len(use)).index_fill_(0, p.bins(c).unique(), 1).bool()
    assert torch.allclose(use[reachable], p.h[0][reachable] / p.h[0][reachable].sum(), atol=1e-4)
    # it knows only the distance: cells at the same distance get the same probability
    d = torch.cdist(c, p.cells)[0]
    i = int((d - 0.5).abs().argmin())
    same = (d - d[i]).abs() < 1e-5
    assert same.sum() > 4 and lp[0][same].std() < 1e-5


def test_the_fixation_moves_the_prior():
    p = _prior()
    c = p.cells[[100, 700]]
    lp = p.log_prior(c, 2)
    assert (torch.cdist(c, p.cells) * lp.exp()).sum(1).max() < 0.8
    assert not torch.allclose(lp[0], lp[1])


def test_the_price_makes_an_overused_bin_cheaper_to_leave_and_holds_the_average():
    """Scores that push every image to long saccades: the calibrated average returns to the human shares."""
    p = _prior(lr=0.3)
    c = torch.zeros(8, 2)
    push = 6.0 * torch.cdist(c, p.cells)
    before = (p.usage(torch.softmax(push + p.log_prior(c, 1), 1), c).mean(0) - p.h[0]).abs().sum()
    for _ in range(200):
        p.update(1, p.usage(torch.softmax(push + p.log_prior(c, 1), 1), c).mean(0))
    after = (p.usage(torch.softmax(push + p.log_prior(c, 1), 1), c).mean(0) - p.h[0]).abs().sum()
    assert before > 0.8 and after < 0.1
    assert p.price[1].abs().sum() == 0  # the other saccade indices are untouched


def test_human_shares_sum_to_one():
    for split in ("train", "valid"):
        assert torch.allclose(human_counts(split).sum(1), torch.ones(6, dtype=torch.float64))


def _joint(root, **kw):
    task = _TinyTask(_cfg(root, supervise="every"), rl=_rl(**{**PRIOR, **kw}))
    model, _ = task.build_model(torch.device("cpu"))
    return task, task.build_policy(model, device=torch.device("cpu"), canvas_grid=32,
                                   generator=torch.Generator().manual_seed(0))


def test_the_kl_of_the_prior_itself_is_zero_and_grows_with_the_scores(fake_cs18):
    root, _ = fake_cs18
    _, jp = _joint(root)
    c = torch.zeros(4, 2)
    lp = jp.prior.log_prior(c, 1)
    kw = dict(depth=1, flat_idx=torch.arange(4) + 500, reward=torch.randn(4), mask=torch.tensor([True, True, False, True]),
              log_prior=lp, centres=c)
    jp.prior_loss(scores=lp.clone().requires_grad_(), **kw)
    assert abs(float(jp._prior_log[-1]["kl_rewarded"])) < 1e-5
    s = (lp + torch.randn_like(lp)).requires_grad_()
    jp.prior_loss(scores=s, **kw).backward()
    assert float(jp._prior_log[-1]["kl_rewarded"]) > 0.1
    assert s.grad[2].abs().sum() > 0  # the unrewarded row gets the KL term only, but gets it


def test_refused_outside_pg_and_with_a_saccade_cost(fake_cs18):
    root, _ = fake_cs18
    for bad in ({"objective": "qreg", "entropy_target": None, "entropy_alpha_min": None, "entropy_update": "per_glimpse"},
                {"saccade_cost": "log", "saccade_cost_weight": 0.1}):
        with pytest.raises(ValueError):
            _joint(root, **bad)


def test_a_tiny_run_validates_with_statistics_and_restores_the_price(fake_cs18, tmp_path):
    root, _ = fake_cs18
    cfg = _cfg(root, supervise="every", saccade_stats=True, eval_policies=("random", "blind", "policy", "sample"))
    from canvit.harness.run import RunSettings, run
    task = _TinyTask(cfg, rl=_rl(**{**PRIOR, "saccade_prior_lr": 0.1}))
    run(task=task, spec=task.default_spec(), settings=RunSettings(
        n_steps=2, eval_every=1, log_every=1, grad_clip=1.0, amp=False, seed=0, device="cpu", tracker="none",
        run_dir=tmp_path))
    last = [json.loads(x) for x in open(tmp_path / "eval.jsonl")][-1]
    for rule in ("random", "blind", "policy", "sample"):
        assert 0 <= last[f"sacc_tv_t1_{rule}"] <= 1
    assert "len_mi_t1_sample" in last and "len_mi_t1_random" not in last
    jp = task._joint
    assert float(jp.prior.price.abs().sum()) > 0
    sd = jp.state_dict()
    old = jp.prior.price.clone()
    jp.prior.price = torch.zeros_like(old)
    jp.load_state_dict(sd)
    assert torch.equal(jp.prior.price, old)


def test_hit_bonus_pays_once_per_episode_and_only_inside_the_box(fake_cs18):
    from canvit.search.task import BoundSearchTask
    root, _ = fake_cs18
    cfg = _cfg(root, supervise="every", hit_bonus=0.5)
    boxes = torch.tensor([[[-0.2, -0.2, 0.2, 0.2]], [[float("nan")] * 4]])
    b = BoundSearchTask(model=None, targets=torch.tensor([0, 1]), boxes=boxes, canvas_grid=32, cfg=cfg)
    inside, outside = torch.tensor([[0.0, 0.0], [0.0, 0.0]]), torch.tensor([[0.9, 0.9], [0.9, 0.9]])
    assert b.glimpse_bonus(outside, 1).tolist() == [0.0, 0.0]
    assert b.glimpse_bonus(inside, 2).tolist() == [0.5, 0.0]  # absent trial never paid
    assert b.glimpse_bonus(inside, 3).tolist() == [0.0, 0.0]  # once per episode
    assert b.glimpse_bonus(inside, 1).tolist() == [0.5, 0.0]  # a new episode resets
    assert not hasattr(BoundSearchTask(model=None, targets=torch.tensor([0, 1]), boxes=boxes, canvas_grid=32,
                                       cfg=_cfg(root, supervise="every")), "glimpse_bonus")


def test_a_budget_family_gives_each_row_its_own_lengths_and_price():
    p = SaccadePrior(vp_flat=fixation_candidates(32).reshape(-1, 3), lr=0.3, device=torch.device("cpu"),
                     scales=(0.5, 1.0, 1.6), scale_eval=1.0)
    c = torch.zeros(3, 2)
    p.rows = torch.tensor([0, 1, 2])
    mean_len = (p.log_prior(c, 1).exp() * torch.cdist(c, p.cells)).sum(1)
    assert mean_len[0] < mean_len[1] < mean_len[2]
    p.rows = None  # eval budget (1.0) for every row
    assert torch.allclose(p.log_prior(c, 1)[0], p.log_prior(c, 1)[2])
    assert p.features(3, torch.tensor([0, 1, 2]))[:, 0].tolist() == pytest.approx([-0.6931, 0.0, 0.47], abs=1e-3)
    p.rows = torch.tensor([0, 0, 2])
    p.update_rows(1, p.usage(torch.full((3, 1024), 1 / 1024), c))  # uniform usage: too long for s=0.5
    assert p.price_all[0, 0].abs().sum() > 0 and p.price_all[2, 0].abs().sum() > 0
    assert p.price_all[1].abs().sum() == 0  # budget 1.0 had no rows


def test_a_tiny_conditioned_run_trains_validates_and_round_trips(fake_cs18, tmp_path):
    root, _ = fake_cs18
    from canvit.harness.run import RunSettings, run
    task = _TinyTask(_cfg(root, supervise="every", saccade_stats=True, eval_policies=("policy", "sample"), hit_bonus=1.0),
                     rl=_rl(**{**PRIOR, "saccade_prior_lr": 0.1, "saccade_prior_scales": (0.5, 1.0), "saccade_prior_scale_eval": 1.0}))
    run(task=task, spec=task.default_spec(), settings=RunSettings(
        n_steps=2, eval_every=1, log_every=1, grad_clip=1.0, amp=False, seed=0, device="cpu", tracker="none",
        run_dir=tmp_path))
    jp = task._joint
    assert jp.prior.conditioned and jp.prior.rows is None or jp.prior.rows.shape[0] == 2
    assert float(jp.prior.price_all.abs().sum()) > 0
    sd = jp.state_dict()
    old = jp.prior.price_all.clone()
    jp.prior.price_all = torch.zeros_like(old)
    jp.load_state_dict(sd)
    assert torch.equal(jp.prior.price_all, old)


def test_the_histogram_penalty_alone_pulls_free_scores_to_the_human_average():
    """exp46 ``loss`` mode: gradient descent on lambda * KL(avg || human) moves scores (standing in for the network's
    weights) from long saccades everywhere to the human length average, lambda by its dual step."""
    p = SaccadePrior(vp_flat=fixation_candidates(32).reshape(-1, 3), lr=0.0, device=torch.device("cpu"), mode="loss",
                     hist_kl=0.005, hist_lr=1.0)
    c = p.cells[torch.randint(1024, (16,), generator=torch.Generator().manual_seed(0))]
    s = (4.0 * torch.cdist(c, p.cells)).requires_grad_()
    opt = torch.optim.Adam([s], lr=0.05)  # (plain SGD with a large step saturates the rows and stalls)
    _, kl0, _ = p.hist_penalty(torch.softmax(s, 1), c, 1)
    for _ in range(300):
        pen, kl, g = p.hist_penalty(torch.softmax(s, 1), c, 1)
        opt.zero_grad()
        pen.backward()
        opt.step()
        p.hist_step(1, kl, g)
    assert float(kl0) > 0.5 and float(kl) < 0.01
    assert p.hist_lambda[0, 0] > 0 and p.hist_lambda[0, 1:].abs().sum() == 0


def test_loss_mode_scores_are_the_bare_network_and_the_lambda_round_trips(fake_cs18, tmp_path, monkeypatch):
    root, _ = fake_cs18
    from canvit.harness.run import RunSettings, run
    from canvit.harness.rollout.selector import PolicySelector
    bare, select = {}, PolicySelector.select

    def spy(self, **kw):  # the scores the fixation is drawn from minus the scorer's own output, per glimpse
        raw = {}
        h = self.net.register_forward_hook(lambda m, a, out: raw.update(x=out.detach().flatten(1)))
        r = select(self, **kw)
        h.remove()
        if raw:
            bare.setdefault(key[0], []).append(float((self.last_aux["scores"].detach() - raw["x"]).abs().max()))
        return r

    monkeypatch.setattr(PolicySelector, "select", spy)
    key = ["output"]  # positive control: exp45's output prior must differ from the scorer's output
    ctl = _TinyTask(_cfg(root, supervise="every"), rl=_rl(**PRIOR))
    run(task=ctl, spec=ctl.default_spec(), settings=RunSettings(
        n_steps=1, eval_every=1, log_every=1, grad_clip=1.0, amp=False, seed=0, device="cpu", tracker="none",
        run_dir=tmp_path / "ctl"))
    assert bare["output"] and min(bare["output"]) > 0.1
    for reg in ("kl", "entropy"):
        key[0] = reg
        task = _TinyTask(_cfg(root, supervise="every", saccade_stats=True, eval_policies=("policy", "sample")),
                         rl=_rl(**{**PRIOR, "saccade_prior_mode": "loss", "saccade_prior_reg": reg,
                                   "efcopy_form": "eccentricity"}))
        run(task=task, spec=task.default_spec(), settings=RunSettings(
            n_steps=2, eval_every=1, log_every=1, grad_clip=1.0, amp=False, seed=0, device="cpu", tracker="none",
            run_dir=tmp_path / reg))
        jp = task._joint
        assert float(jp.prior.hist_lambda.abs().sum()) > 0
        assert bare[reg] and max(bare[reg]) == 0.0, "loss mode adds something to the scorer's output"
        sd = jp.state_dict()
        old = jp.prior.hist_lambda.clone()
        jp.prior.hist_lambda = torch.zeros_like(old)
        jp.load_state_dict(sd)
        assert torch.equal(jp.prior.hist_lambda, old)
    with pytest.raises(ValueError):
        _joint(root, saccade_prior_mode="loss", saccade_prior_lr=0.1)


def test_eccentricity_map_is_the_distance_from_the_fixation():
    from canvit.core.policy.features import eccentricity_map
    m = eccentricity_map(torch.tensor([[-1.0, -1.0]]), 32)[0, 0]
    assert m.shape == (32, 32) and m[0, 0] < 0.03 and abs(float(m[-1, -1]) - (2 - 1 / 32) / 2) < 1e-5


def test_with_a_running_average_sharp_trials_that_match_on_average_are_not_penalised():
    """64 one-hot trials whose lengths follow the human shares only ON AVERAGE: the batch KL sits at its finite-sample
    noise floor (far above a 0.01 budget), the running KL is small, and the running gradient is ~0."""
    p = SaccadePrior(vp_flat=fixation_candidates(32).reshape(-1, 3), lr=0.0, device=torch.device("cpu"), mode="loss",
                     hist_ema=0.98, hist_lambda0=1.0)
    c = torch.zeros(64, 2)
    b = p.bins(c)[0]
    gen = torch.Generator().manual_seed(0)
    batch_kl, last = [], None
    for _ in range(300):
        k = torch.multinomial(p.h[0], 64, replacement=True, generator=gen)  # a human length per trial
        cell = torch.stack([torch.nonzero(b == kk)[0, 0] if (b == kk).any() else torch.tensor(0) for kk in k])
        probs = torch.nn.functional.one_hot(cell, 1024).float().requires_grad_()
        avg = p.usage(probs.detach(), c).mean(0).clamp_min(1e-8)
        batch_kl.append(float((avg * (avg / p.h[0]).log()).sum()))
        pen, last, _ = p.hist_penalty(probs, c, 1)
    assert sum(batch_kl) / len(batch_kl) > 0.04 and float(last) < 0.02


def test_a_conditioned_loss_mode_holds_each_budget_at_its_own_lengths(fake_cs18, tmp_path):
    """Budget family in ``loss`` mode: one lambda and running histogram per budget; scores pushed by the penalty alone
    give the s = 0.5 trials shorter saccades than the s = 1.4 trials; a tiny run trains, validates and round-trips."""
    p = SaccadePrior(vp_flat=fixation_candidates(32).reshape(-1, 3), lr=0.0, device=torch.device("cpu"), mode="loss",
                     scales=(0.5, 1.4), scale_eval=1.4, hist_ema=0.9, hist_lr=1.0)
    gen = torch.Generator().manual_seed(0)
    c = p.cells[torch.randint(1024, (32,), generator=gen)]
    p.rows = torch.arange(32) % 2
    s = torch.zeros(32, 1024, requires_grad=True)
    opt = torch.optim.Adam([s], lr=0.05)
    for _ in range(300):
        pen, kl, g = p.hist_penalty(torch.softmax(s, 1), c, 1)
        opt.zero_grad()
        pen.backward()
        opt.step()
        p.hist_step(1, kl, g)
    mean_len = (torch.softmax(s, 1) * torch.cdist(c, p.cells)).sum(1)
    assert mean_len[p.rows == 0].mean() < 0.7 * mean_len[p.rows == 1].mean()
    assert float(kl.max()) < 0.05 and p.hist_lambda.shape == (2, 6)
    root, _ = fake_cs18
    from canvit.harness.run import RunSettings, run
    task = _TinyTask(_cfg(root, supervise="every", saccade_stats=True, eval_policies=("policy", "sample")),
                     rl=_rl(**{**PRIOR, "saccade_prior_mode": "loss", "saccade_prior_reg": "entropy",
                               "saccade_hist_ema": 0.9, "saccade_prior_scales": (0.5, 1.0), "saccade_prior_scale_eval": 1.0}))
    run(task=task, spec=task.default_spec(), settings=RunSettings(
        n_steps=2, eval_every=1, log_every=1, grad_clip=1.0, amp=False, seed=0, device="cpu", tracker="none",
        run_dir=tmp_path))
    jp = task._joint
    sd = jp.state_dict()
    old = jp.prior.hist_avg.clone()
    jp.prior.hist_avg = torch.zeros_like(old)
    jp.load_state_dict(sd)
    assert torch.equal(jp.prior.hist_avg, old) and old.shape == (2, 6, 12)


def test_the_gaze_centred_bias_field_follows_the_fixation_and_zooms():
    from canvit.harness.policy.retino_bias import GAIN, RetinoBias
    cells = fixation_candidates(32).reshape(-1, 3)[:, :2]
    rb = RetinoBias(grid=32)
    c = cells[[0, 500]]
    assert rb(cells, c, 1).abs().sum() == 0  # zero init: no bias
    with torch.no_grad():
        rb.weight[0, 31 + 2, 31] = 1.0  # offset (dy, dx) = (+2, 0) cells, saccade 1
    out = rb(cells, c, 1)
    d = (cells[None] - c[:, None]) * 16  # offsets in cells
    hit = (d[..., 0].round() == 2) & (d[..., 1].round() == 0)
    assert torch.allclose(out[hit], torch.full_like(out[hit], GAIN)) and out[~hit].abs().max() < 1e-5
    assert rb(cells, c, 2).abs().sum() == 0  # another saccade index has its own map
    rb.zoom = 2.0
    out = rb(cells, c, 1)
    hit4 = (d[..., 0].round() == 4) & (d[..., 1].round() == 0)
    assert torch.allclose(out[hit4], torch.full_like(out[hit4], GAIN))  # the same map, twice the amplitude


def test_a_tiny_run_with_the_bias_field_trains_it_and_saves_it(fake_cs18, tmp_path):
    root, _ = fake_cs18
    from canvit.harness.run import RunSettings, run
    task = _TinyTask(_cfg(root, supervise="every", saccade_stats=True, eval_policies=("policy", "sample")),
                     rl=_rl(**{**PRIOR, "saccade_prior_mode": "loss", "saccade_prior_reg": "entropy", "retino_bias": True}))
    run(task=task, spec=task.default_spec(), settings=RunSettings(
        n_steps=2, eval_every=1, log_every=1, grad_clip=1.0, amp=False, seed=0, device="cpu", tracker="none",
        run_dir=tmp_path))
    jp = task._joint
    assert float(jp.scorer.retino_bias.weight.abs().sum()) > 0
    assert "retino_bias.weight" in jp.state_dict()["scorer"]

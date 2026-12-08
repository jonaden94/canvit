"""Human alignment during training (canvit.scanpath.online) on the tiny random search model and fake human data
(CPU): the cache, the grid-level scores against the full pipeline's density, and the training hook (off by default;
on, it changes nothing the run computes)."""

import logging

import numpy as np
import pysaliency
import pytest
import torch

from canvit.harness.run import RunSettings, run
from canvit.scanpath.data import letterbox_geometry, parse_display_frame
from canvit.scanpath.models import grid_log_density
from canvit.scanpath.online import (SETS, HumanEval, build, build_fit_score, calibrated_log_probs, fit_calibration,
                                     saccade_stats)
from canvit.scanpath.tests.test_canvit_models import _episode, _in1k_episode
from canvit.search.tests.test_search_task import _cfg, _rl, _TinyTask

FIT = {"bandwidth": 0.05, "eps": 1e-3}


def _fv(stimuli, fixations):
    """The same images and scanpaths as free viewing: no ``task`` attribute (no cue)."""
    return pysaliency.FileStimuli(list(stimuli.filenames)), fixations


@pytest.fixture(scope="module")
def cache(fake_search, tmp_path_factory):
    _, _, sv, fv = fake_search
    frame = parse_display_frame(_TinyTask.display_frame)
    data = build((sv, fv), _fv(sv, fv), fit_cs18=FIT, fit_fv=FIT, scene=224, frame=frame, n_images=1, seed=0)
    path = tmp_path_factory.mktemp("online") / "human.pt"
    torch.save(data, path)
    return path


def _eval(cache, task, **kw):
    return HumanEval.load(cache, task=task, device=torch.device("cpu"), batch_size=3, **kw)


def test_the_cache_holds_the_same_images_for_every_set(cache):
    d = torch.load(cache, weights_only=False)
    for s in SETS:
        S = d["sets"][s]
        assert len(S["image"]) == len(S["cue"]) == len(S["fix"]) == len(S["length"]) > 0
        used = torch.unique(S["image"])
        for m in ("cb", "human"):
            assert torch.allclose(S[m][used].sum(-1), torch.ones(len(used)))
            assert (S[m][used] * (d["frac"][used] == 0)).sum() == 0  # no mass off the image
    assert set(d["sets"]["fv"]["image"].tolist()) == set(d["sets"]["tp"]["image"].tolist()) | set(
        d["sets"]["ta"]["image"].tolist())
    assert (d["sets"]["fv"]["cue"] == -1).all() and (d["sets"]["tp"]["cue"] >= 0).all()
    assert all(d["images"][i].any() for i in range(len(d["images"])))


def test_grid_ll_equals_the_full_pipelines_density(fake_cs18, cache):
    """ll_tp is pysaliency's LL of the policy's grid density (models.grid_log_density at the fixation's pixel),
    image-averaged; IG = LL minus the centre bias's grid LL."""
    ep = _episode(fake_cs18[0])
    he = _eval(cache, ep.task, max_fixations=3)
    got = he(task=ep.task, model=ep.model, joint=ep.joint)
    d, S = he.data, he.data["sets"]["tp"]
    rows = torch.arange(len(S["image"]))
    b = he._batch("tp", rows)
    logits = ep.run(b, 3)["policy"]
    vals, imgs = [], []
    for r in range(len(rows)):
        i = int(S["image"][r])
        h, w = (int(v) for v in d["hw"][i])
        frame = tuple(d["frame"]) if d["frame"] is not None else None
        for t in range(1, min(4, int(S["length"][r]))):
            ld = grid_log_density(logits[r, t - 1].numpy(), hw=(h, w), scene=d["scene"], frame=frame)
            x, y = S["fix"][r, t].tolist()  # scene -> pixel (inverse letterbox)
            ch, cw, top, left = letterbox_geometry(h, w, d["scene"], frame)
            px = int(((x + 1) / 2 * d["scene"] - left) * w / cw)
            py = int(((y + 1) / 2 * d["scene"] - top) * h / ch)
            vals.append((ld[min(py, h - 1), min(px, w - 1)] + np.log(h * w)) / np.log(2))
            imgs.append(i)
    want = np.mean([np.mean([v for v, j in zip(vals, imgs) if j == i]) for i in sorted(set(imgs))])
    assert got["ll_tp"] == pytest.approx(want, abs=0.05)  # cell edges: a fixation's pixel vs its exact position
    assert np.isfinite([got[k] for k in got]).all()
    assert got["entropy_tp"] > 0 and got["sacc_len_tp"] > 0 and got["sacc_len_human_tp"] > 0


def test_the_evaluation_leaves_rng_and_modes_untouched(fake_cs18, cache):
    ep = _episode(fake_cs18[0])
    ep.model.train()
    ep.joint.scorer.train()
    sels = [s for s in (ep.joint.policy_selector, getattr(ep.joint.policy_selector, "fallback", None),
                        ep.joint.random_selector) if isinstance(getattr(s, "generator", None), torch.Generator)]
    assert sels  # the tiny policy has generators, so the check below is not empty
    before = [torch.get_rng_state()] + [s.generator.get_state() for s in sels]
    _eval(cache, ep.task)(task=ep.task, model=ep.model, joint=ep.joint)
    after = [torch.get_rng_state()] + [s.generator.get_state() for s in sels]
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert ep.model.training and ep.joint.scorer.training


def test_a_non_search_policy_is_scored_without_cues(cache):
    ep = _in1k_episode()  # 8 x 8 grid, no cue; its display frame differs, so the frame check is bypassed
    he = HumanEval(data=torch.load(cache, weights_only=False), device=torch.device("cpu"), batch_size=4)
    got = he(task=ep.task, model=ep.model, joint=ep.joint)
    assert set(got) == {f"{m}_{s}" for s in SETS for m in ("ig", "ll", "entropy", "entropy_human", "sacc_len",
                                                           "sacc_len_human")}
    assert np.isfinite(list(got.values())).all()
    assert got["entropy_tp"] <= np.log(64) + 1e-6


def test_a_cache_for_another_scene_or_frame_is_refused(fake_cs18, cache, tmp_path):
    ep = _episode(fake_cs18[0])
    d = torch.load(cache, weights_only=False)
    for change in ({"scene": 512}, {"frame": None}):
        p = tmp_path / "other.pt"
        torch.save(d | change, p)
        with pytest.raises(ValueError):
            HumanEval.load(p, task=ep.task, device=torch.device("cpu"))


def _run(task, **kw):
    settings = RunSettings(n_steps=2, eval_every=2, log_every=1, grad_clip=1.0, amp=False, seed=0, device="cpu",
                           tracker="none", **kw)
    return run(task=task, spec=task.default_spec(), settings=settings)


def test_training_with_the_human_eval_is_the_same_run(fake_cs18, cache, caplog):
    """On, the hook logs val/human/* at the eval step and changes nothing else the run computes."""
    root, _ = fake_cs18
    off = _run(_TinyTask(_cfg(root), rl=_rl()))
    with caplog.at_level(logging.INFO, logger="canvit.harness.run"):
        on = _run(_TinyTask(_cfg(root), rl=_rl()), human_eval_every=2, human_eval_data=cache)
    timing = {"data_pct", "gpu_pct"}  # wall-clock shares; everything the run computes must match exactly
    assert {k: v for k, v in off.items() if k not in timing} == {k: v for k, v in on.items() if k not in timing}
    assert "val/human/ig_tp" in caplog.text


def test_human_eval_every_must_be_a_multiple_of_eval_every(fake_cs18, cache):
    root, _ = fake_cs18
    with pytest.raises(ValueError, match="multiple"):
        _run(_TinyTask(_cfg(root), rl=_rl()), human_eval_every=3, human_eval_data=cache)


# --- the training-time cache (c2, 2026-12-07/08): scored on VALID target present, calibrated on TRAIN ------------

@pytest.fixture(scope="module")
def fs_cache(fake_search, tmp_path_factory):
    st, ft, sv, fv = fake_search  # train 8 / val 4 stimuli, the even ones target present, 3 scanpaths each
    frame = parse_display_frame(_TinyTask.display_frame)
    data = build_fit_score((st, ft), (sv, fv), fit=FIT, scene=224, frame=frame, n_stimuli=2, per_stimulus=3, seed=0)
    path = tmp_path_factory.mktemp("online_fs") / "human_fit_score.pt"
    torch.save(data, path)
    return path, (st, ft), (sv, fv)


def test_the_fit_score_cache_scores_valid_and_calibrates_on_train(fs_cache):
    path, (st, ft), (sv, fv) = fs_cache
    d = torch.load(path, weights_only=False)
    assert set(d["sets"]) == {"tp", "fit"} and d["kind"] == "fit_score"
    assert d["sets"]["tp"]["role"] == "score" and d["sets"]["fit"]["role"] == "calibration"

    def tp_stimuli(fx):
        sa = fx.scanpaths.scanpath_attributes
        return set(np.unique(np.asarray(fx.scanpaths.n)[np.asarray(sa["target_present"]) == 1]).tolist())
    for name, fx, part in (("tp", fv, "validation"), ("fit", ft, "train")):
        S = d["sets"][name]
        imgs = torch.unique(S["image"]).tolist()
        assert {d["cs18_part"][i] for i in imgs} == {part}
        assert {d["cs18_stimulus"][i] for i in imgs} <= tp_stimuli(fx)
        c = d["content"][S["image"]]  # the target box lies on the image
        assert (S["bbox"][:, 0] >= c[:, 0] - 1e-5).all() and (S["bbox"][:, 3] <= c[:, 3] + 1e-5).all()
        assert torch.allclose(S["cb"][imgs].sum(-1), torch.ones(len(imgs)))


def test_saccade_stats_on_known_scanpaths():
    g = torch.Generator().manual_seed(0)
    N = 50
    start = torch.zeros(N, 2)
    tgt = torch.rand(N, 2, generator=g) * 1.6 - 0.8
    bbox = torch.cat([tgt - 0.05, tgt + 0.05], -1)
    own = torch.stack([start, start + (tgt - start) * 0.5], 1)  # a saccade half way to the target
    st = saccade_stats(own, own.clone(), torch.full((N,), 2), bbox, cell=2 / 32)
    assert st["len_rho_t1"] == pytest.approx(1.0) and st["len_rho_human_t1"] == pytest.approx(1.0)
    assert st["sacc_w1_t1"] == 0.0 and st["sacc_w1"] == 0.0
    far = torch.stack([start, start + torch.tensor([1.0, 0.0])], 1)
    assert saccade_stats(far, own, torch.full((N,), 2), bbox, cell=2 / 32)["sacc_w1"] > 0.1


def _synthetic(n=600, h=10, w=16, seed=0, power=3.0):
    """Maps x ~ U(0,1), next fixations drawn from p ~ x^power * (a centre bias): a known monotone transform."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, h, w, generator=g)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    cb = torch.exp(-(xx ** 2 + yy ** 2))
    p = (x ** power * cb).reshape(n, -1)
    p = p / p.sum(1, keepdim=True)
    k = torch.multinomial(p, 1, generator=g).squeeze(1)
    return x, torch.stack([k // w, k % w], -1), torch.arange(n) // 3, p


def test_the_calibration_recovers_a_known_monotone_transform():
    x, rc, img, p = _synthetic()
    smp, smin, smax = fit_calibration(x, rc, img, blur_cells=0.4)
    lp = calibrated_log_probs(smp, smin, smax, x)[torch.arange(len(x)), rc[:, 0], rc[:, 1]]
    true = p.log()[torch.arange(len(x)), rc[:, 0] * x.shape[2] + rc[:, 1]]
    raw = (x / x.sum((1, 2), keepdim=True)).log()[torch.arange(len(x)), rc[:, 0], rc[:, 1]]
    assert float(lp.mean()) > float(raw.mean()) + 0.2  # calibration helps a lot here
    assert float(lp.mean()) == pytest.approx(float(true.mean()), abs=0.1)  # and gets close to the truth (nats)


def test_the_calibrated_score_ignores_a_monotone_change_of_the_maps():
    """What the metric exists for: a sharper or flatter readout of the SAME ranking scores the same."""
    x, rc, img, _ = _synthetic(seed=1)
    out = []
    for m in (x, x ** 3):
        smp, smin, smax = fit_calibration(m, rc, img, blur_cells=0.4)
        out.append(float(calibrated_log_probs(smp, smin, smax, m)[torch.arange(len(m)), rc[:, 0], rc[:, 1]].mean()))
    assert out[0] == pytest.approx(out[1], abs=0.03)


def test_the_fit_equals_pysaliencys_conversion_on_static_maps(fake_search):
    """For a model WITHOUT history (one static map per image) our fit over (map, fixation) pairs is pysaliency's
    optimize_saliency_map_conversion: the same log-likelihood, on the device pysaliency picks. (Blur below a pixel
    barely changes the likelihood, so its sigma is not identifiable and is not compared; on another device SLSQP
    takes another path, measured -0.03 nats on CPU vs GPU.)"""
    from pysaliency.saliency_map_conversion_torch import optimize_saliency_map_conversion
    _, _, sv, fv = fake_search
    model = pysaliency.GaussianSaliencyMapModel(width=0.3)
    ref = optimize_saliency_map_conversion(model, sv, fv, blur_radius=2.0, minimize_options={"iprint": 0, "disp": False})
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # as pysaliency's own fit
    maps = torch.stack([torch.from_numpy(model.saliency_map(sv.stimuli[n])).float() for n in fv.n]).to(dev)
    rc = torch.stack([torch.from_numpy(np.asarray(fv.y_int)), torch.from_numpy(np.asarray(fv.x_int))], -1).long().to(dev)
    smp, smin, smax = fit_calibration(maps, rc, torch.from_numpy(np.asarray(fv.n)).to(dev), blur_cells=2.0)
    lp = calibrated_log_probs(smp, smin, smax, maps)[torch.arange(len(maps)), rc[:, 0], rc[:, 1]]
    assert float(lp.double().mean()) == pytest.approx(float(np.mean(ref.log_likelihoods(sv, fv))), abs=1e-3)


def test_the_human_eval_scores_valid_with_a_calibration_fitted_on_train(fake_cs18, fs_cache):
    path = fs_cache[0]
    ep = _episode(fake_cs18[0])
    he = _eval(path, ep.task, max_fixations=3)
    got = he(task=ep.task, model=ep.model, joint=ep.joint)
    for k in ("ig_tp", "ig_cal_tp", "len_rho_t1_tp", "len_rho_human_t1_tp", "sacc_w1_tp", "episodes_seconds",
              "calibration_seconds"):
        assert k in got and np.isfinite(got[k]), k
    assert not any(k.endswith("_fit") for k in got)  # the calibration part is never scored itself


def test_queued_calibrations_in_parallel_processes_equal_the_direct_fit(fs_cache):
    """Several retinas: their fits run in spawned CPU processes; each result equals the fit run directly."""
    from canvit.scanpath.online import _calib_job
    x, rc, img, _ = _synthetic(n=120, h=6, w=8)
    jobs = [{"fit": dict(sal=x ** p, rc=rc, img=img, blur=0.4),
             "score": dict(sal=x ** p, rc=rc, img=img, cb_lp=torch.zeros(len(x)), s=s)} for s, p in (("a", 1.0), ("b", 2.0))]
    he = HumanEval(data=torch.load(fs_cache[0], weights_only=False), device=torch.device("cpu"))
    outs = [{}, {}]
    he._pending = [(o, j) for o, j in zip(outs, jobs)]
    he._run_calibrations()
    for o, j in zip(outs, jobs):
        assert o == pytest.approx(_calib_job(j)) and set(o) == {f"ig_cal_{j['score']['s']}"}


@pytest.fixture(scope="module")
def cs18_prototype_release(tmp_path_factory):
    """The visual-prompt tables PrototypePrompts reads, with vp_test boxes for every COCO-Search18 category."""
    import pandas as pd

    from canvit.search.data import COCO_SEARCH18_CLASSES
    root = tmp_path_factory.mktemp("vp_release")
    g = np.random.default_rng(0)
    n = 2 * len(COCO_SEARCH18_CLASSES)
    np.save(root / "vp_features.npy", g.normal(size=(n, 14, 768)).astype(np.float16))
    pd.DataFrame({"vp_idx": np.arange(n), "box_id": [f"src|ann:{i}" for i in range(n)],
                  "coverage": [g.random(14).astype(np.float32) for _ in range(n)]}).to_parquet(root / "vp_boxes.parquet")
    pd.DataFrame({"category": [c for c in COCO_SEARCH18_CLASSES for _ in range(2)], "vp_idx": np.arange(n)}
                 ).to_parquet(root / "vp_test.parquet")
    return root


@pytest.mark.parametrize("share", [0.5, 1.0])
def test_a_prompt_cued_model_is_scored_per_prompt_type(fake_cs18, fs_cache, cs18_prototype_release, share):
    """Prompt-cued search: one set of keys per prompt type it validates (text/..., visual/...), each with its own
    calibration; text uses the category name, visual its average picture cue (the release's vp_test); the two
    differ. A type's numbers do not depend on the other type running (sampling seeded per type)."""
    from dataclasses import replace

    from canvit.scanpath.tests.test_canvit_models import _prompt_episode
    ep = _prompt_episode(visual_share=share)
    ep.task.cfg = replace(ep.task.cfg, release_dir=cs18_prototype_release)
    he = _eval(fs_cache[0], ep.task, max_fixations=3)
    got = he(task=ep.task, model=ep.model, joint=ep.joint)
    types = ["text", "visual"] if share == 0.5 else ["visual"]
    for ty in types:
        for k in ("ig_tp", "ig_cal_tp", "len_rho_t1_tp", "sacc_w1_tp"):
            assert np.isfinite(got[f"{ty}/{k}"]), (ty, k)
    assert not any(k.startswith("ig") for k in got)  # no unprefixed score keys
    assert ("text/ig_tp" in got) == (share == 0.5)
    if share == 0.5:
        assert got["text/ig_tp"] != got["visual/ig_tp"]
        alone = _prompt_episode(visual_share=1.0)
        alone.task.cfg = replace(alone.task.cfg, release_dir=cs18_prototype_release)
        solo = _eval(fs_cache[0], alone.task, max_fixations=3)(task=alone.task, model=alone.model, joint=alone.joint)
        for k in ("visual/ig_tp", "visual/ig_cal_tp", "visual/sacc_w1_tp"):
            assert solo[k] == pytest.approx(got[k], abs=1e-6), k


def test_a_cosine_map_model_is_scored(fake_cs18, fs_cache, cs18_prototype_release):
    """--cfg.prompt.cosine-map: the policy reads the cosine map as a channel, so the human eval's own rollout hands
    it the map (RolloutCtx.task_map); without it the selector refuses. Finite scores per prompt type."""
    from dataclasses import replace

    from canvit.scanpath.tests.test_canvit_models import _prompt_episode
    ep = _prompt_episode(visual_share=0.5, cosine_map=True)
    assert ep.joint.policy_selector.task_map
    ep.task.cfg = replace(ep.task.cfg, release_dir=cs18_prototype_release)
    got = _eval(fs_cache[0], ep.task, max_fixations=3)(task=ep.task, model=ep.model, joint=ep.joint)
    for ty in ("text", "visual"):
        for k in ("ig_tp", "ig_cal_tp", "len_rho_t1_tp", "sacc_w1_tp"):
            assert np.isfinite(got[f"{ty}/{k}"]), (ty, k)

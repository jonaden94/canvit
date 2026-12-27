"""The gaze task on a synthetic scanpath pool with a tiny random foveated backbone (CPU)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from canvit.core.policy.net import ViewpointScorer
from canvit.gaze.config import GazeConfig
from canvit.gaze.model import HISTORY_CHANNELS, CanViTForGaze, GazeHead, history_maps
from canvit.gaze.pool import assign_splits, deepgaze_blocks, fold_split
from canvit.gaze.task import GazeRunTask, mixed_retinas, replay, use_retina
from canvit.harness.run import RunSettings, run
from canvit.search.tests.test_search_task import _FOVEATED

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    """Two sets, 10 pictures each, 3 people; 2-6 fixations per scanpath. Plus C: test pictures only (as OSIE)."""
    import pysaliency
    from pysaliency.datasets import ScanpathFixations, Scanpaths
    root = tmp_path_factory.mktemp("pool")
    rng = np.random.default_rng(0)
    for name, (h, w) in {"A": (60, 80), "B": (70, 50), "C": (60, 80)}.items():
        d = root / name
        d.mkdir()
        files = []
        for i in range(10):
            files.append(str(d / f"{i}.png"))
            Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(files[-1])
        pic = np.repeat(np.arange(10), 3)
        L = rng.integers(2, 7, len(pic))
        split = np.where(pic < 6, 0, np.where(pic < 8, 1, 2)) if name != "C" else np.full(len(pic), 2)
        sp = Scanpaths(xs=[rng.uniform(0, w, n) for n in L], ys=[rng.uniform(0, h, n) for n in L],
                       ts=[np.arange(n) for n in L], n=pic, subject=np.tile(np.arange(3), 10),
                       scanpath_attributes={"split": split, "picture": pic, "order": (pic % 6) / 6})
        pysaliency.FileStimuli(files).to_hdf5(str(d / "stimuli.hdf5"))
        ScanpathFixations(sp).to_hdf5(str(d / "fixations.hdf5"))
    return root


class _TinyTask(GazeRunTask):
    def build_model(self, device, prior_model_config=None):
        torch.manual_seed(0)
        head_kw = prior_model_config["head_kw"] if prior_model_config else self.head_kw() | {"width": 16, "block_layers": 1,
                                                                                              "levels": 2}
        model = CanViTForGaze(backbone_name="vits16", model_config=_FOVEATED, glimpse_grid_size=None,
                              head_kw=head_kw).to(device)
        for p in model.head.parameters():  # the scorer starts at zero output: give it something to say
            p.data = p.data + 0.05 * torch.randn_like(p)
        return model, model.head


def _task(pool, **kw):
    return _TinyTask(GazeConfig(**{"pool": pool, "sets": ("A", "B"), "scene_size": 224, "max_fixations": 5,
                                   "batch_size": 4, "eval_batch_size": 4, "num_workers": 0, "max_steps": 4,
                                   "warmup_steps": 1, "device": "cpu", "amp": False, "tracker": "none"} | kw))


def _scores(pool, **kw):
    """(batch, the policy's scores [B, T, G*G], bound task) on one mixed batch of both sets."""
    from contextlib import nullcontext

    from torch.utils.data import ConcatDataset

    from canvit.gaze.data import collate
    task = _task(pool, **kw)
    model, _ = task.build_model(CPU)
    model.eval()
    ds = ConcatDataset([task.dataset(0, "train"), task.dataset(1, "train")])
    batch = collate([ds[i] for i in (0, 5, 18, 23)])
    bound, out = replay(task, model, batch, nullcontext())
    return batch, torch.stack([s for _, s in out], 1), bound


def test_history_maps():
    past = torch.tensor([[[-0.5, 0.25], [0.5, -0.25]]])
    m = history_maps(past)
    assert m.shape == (1, HISTORY_CHANNELS, 32, 32)
    c = (torch.arange(32) + 0.5) / 16 - 1
    assert torch.allclose(m[0, 1, 0], c - 0.5) and torch.allclose(m[0, 2, :, 0], c + 0.25)  # newest first: dx, dy
    assert torch.allclose(m[0, 3], torch.hypot(c[None] + 0.5, c[:, None] - 0.25))
    assert m[0, 6:12].abs().sum() == 0  # no 3rd / 4th past fixation
    for x, y in past[0]:  # the all-past map peaks at both
        near = m[0, 12] > 0.6
        assert near[int((y + 1) * 16), int((x + 1) * 16)]
    assert torch.allclose(m[0, 13], torch.tensor(0.2))


def test_a_loaded_policy_gives_the_inner_layers_and_nothing_else():
    """Inner layers = the loaded policy's; output layer, history group and centre-bias weight = those of a
    fresh head of the same seed."""
    kw = {"width": 16, "block_layers": 1, "levels": 2}
    torch.manual_seed(1)
    old = ViewpointScorer(canvas_dim=8, n_scale=1, scales=(1.0,), centers_per_axis=32, action_space="fixation",
                          input_norm="none", groups=("ln_feat",), **kw)
    for p in old.parameters():
        p.data = p.data + 0.1 * torch.randn_like(p)
    old = old.state_dict()

    def fresh():
        torch.manual_seed(0)
        return GazeHead(feature_dim=8, history=True, **kw)
    r0, r1 = fresh(), fresh()
    r1.load_policy(old)
    a, b = r0.scorer.state_dict(), r1.scorer.state_dict()
    as_r0 = {k for k in b if k.startswith(("head.1.", "frontend.proj.1.", "frontend.norm.1."))}
    assert {"head.1.weight", "head.1.bias", "frontend.proj.1.weight"} <= as_r0
    for k in b:
        if k == "frontend.gate":
            assert torch.equal(b[k], torch.cat([old[k], a[k][1:]]))
        else:
            assert torch.equal(b[k], a[k] if k in as_r0 else old[k]), k
    assert torch.equal(r1.prior_weight, r0.prior_weight) and r0.score_scale == r1.score_scale == 1

    # the fixed scale = the features before the output layer times that number
    x = torch.randn(2, 8, 32, 32), torch.rand(2, 3, 2) - 0.5, torch.randn(2, 1024)
    scaled = fresh()
    scaled.load_policy(old, 0.09)
    hook = r1.scorer.head[-1].register_forward_pre_hook(lambda m, a: (a[0] * 0.09,))
    want = r1(*x).log_softmax(-1)
    hook.remove()
    assert torch.allclose(scaled(*x).log_softmax(-1), want, atol=1e-5)
    assert not torch.allclose(r1(*x).log_softmax(-1), want, atol=1e-3)
    # it is in the checkpoint (a rebuilt head gets it back) and is not trained; older checkpoints without it load as 1
    again = fresh()
    again.load_state_dict(scaled.state_dict())
    assert torch.equal(again(*x), scaled(*x)) and "score_scale" not in dict(scaled.named_parameters())
    again.load_state_dict({k: v for k, v in scaled.state_dict().items() if k != "score_scale"})
    assert again.score_scale == 1
    with pytest.raises(ValueError, match="does not fit"):
        fresh().load_policy({k: v for k, v in old.items() if "enc" not in k})


def test_assign_splits_keeps_strata_and_is_nested():
    strata = {i: "a" if i < 100 else "b" for i in range(200)}
    s = assign_splits(strata)
    assert s == assign_splits(strata)
    for grp in (range(100), range(100, 200)):
        assert [sum(s[i][0] == k for i in grp) for k in range(3)] == [80, 10, 10]
        assert sum(s[i][0] == 0 and s[i][1] < 0.1 for i in grp) == 8


def test_loss_is_the_mean_information_gain_and_matches_pysaliency(pool):
    """Loss in nats = mean over scored fixations; its bits over the centre bias = pysaliency's IG of the same
    densities, up to where in a cell the centre bias puts its mass."""
    from canvit.scanpath.models import GridScanpathModel
    batch, scores, bound = _scores(pool)
    total, n = 0.0, 0
    for t in range(scores.shape[1]):
        total += bound.step_loss((t, scores[:, t])).combined / bound.rollout_length
        logp, bias, ok = bound.log_probs((t, scores[:, t]))
        n += int(ok.sum())
        assert torch.isfinite(logp[ok]).all() and torch.isfinite(bias[ok]).all()
        for b in torch.nonzero(ok)[:, 0].tolist():
            data = bound.task.sets[int(batch["set"][b])]
            i = int(batch["scanpath"][b])
            sp = data.fixations.scanpaths
            model = GridScanpathModel({(i, t + 1): scores[b, t].numpy()}, scene_size=224, name="m", temperature=1.0)
            ld = model.conditional_log_density(data.stimuli[int(sp.n[i])], sp.xs[i][:t + 1], sp.ys[i][:t + 1],
                                               sp.ts[i][:t + 1], attributes={"scanpath_index": i})
            from canvit.scanpath.models import _pixel_cells
            cell, count = _pixel_cells(*data.size(i), 224, 32)
            x, y = int(sp.xs[i][t + 1]), int(sp.ys[i][t + 1])
            assert ld[y, x] + np.log(count[cell[y, x]]) == pytest.approx(float(logp[b]), abs=1e-4)
    assert n == bound.n_targets
    per = [bound.log_probs((t, scores[:, t])) for t in range(scores.shape[1])]
    assert float(total) == pytest.approx(-float(sum(lp[ok].sum() for lp, _, ok in per)) / n, rel=1e-5)


def test_what_each_arm_sees(pool):
    """Change one thing at a time in the human's path and see which predictions may move."""
    def moved(**kw):
        torch.manual_seed(0)
        batch, a, _ = _scores(pool, **kw)
        return batch, a
    b, own = moved()
    _, start = moved(glimpses="start")
    _, other = moved(glimpses="other_picture")
    _, blank = moved(glimpses="none", history=False)
    assert torch.allclose(own[:, 0], start[:, 0]) and torch.allclose(own[:, 0], other[:, 0])  # glimpse 0 is the same
    assert not torch.allclose(own[:, 1], start[:, 1]) and not torch.allclose(own[:, 1], other[:, 1])
    assert torch.allclose(blank[0, 0], blank[0, 1])  # no canvas, no history: nothing changes over time
    _, nohist = moved(glimpses="start", history=False)
    assert torch.allclose(nohist[:, 0], nohist[:, 1])  # start glimpse only: nor here
    assert not torch.allclose(start[:, 0], start[:, 1])  # with the history it does


def test_other_picture_glimpses_come_from_another_picture(pool):
    task = _task(pool, glimpses="other_picture")
    d = task.dataset(0, "train")
    for k in range(len(d)):
        i = int(d.indices[k])
        j = d.donor(i)
        assert d.data.picture[i] != d.data.picture[j] and d.data.split[j] == 0
        assert min(d.data.length[j], 5) >= min(d.data.length[i], 5) and d.donor(i) == j
        s = d[k]
        assert torch.equal(s["places"][0], s["fix"][0])
        assert len(s["fix"]) < 2 or not torch.allclose(s["places"][1:], s["fix"][1:])


@pytest.mark.parametrize("n", [1003, 37])
def test_deepgaze_folds_are_pysaliencys(n):
    """Each fold's train / val / test pictures = pysaliency's crossval_split (DeepGaze III's MIT1003 folds)."""
    import pysaliency
    from pysaliency.filter_datasets import crossval_split
    stimuli = pysaliency.Stimuli([np.full((2, 2), i, np.uint16) for i in range(n)])
    fixations = pysaliency.Fixations.create_without_history(np.zeros(n), np.zeros(n), np.arange(n))
    block = deepgaze_blocks(n)
    if n == 1003:
        assert np.bincount(block).tolist() == [101] * 9 + [94]
    for k in range(10):
        ours = fold_split(block, k)
        for s, name in enumerate(("train", "val", "test")):
            st, _ = crossval_split(stimuli, fixations, 10, k, split=name)
            assert sorted(int(x[0, 0]) for x in st.stimuli) == np.flatnonzero(ours == s).tolist()


def test_train_fraction_takes_pictures(pool):
    s = _task(pool).sets[0]
    assert set(s.picture[s.indices("train", 0.5)]) == {0, 1, 2}


def test_a_mirrored_sample_is_the_sample_of_the_mirrored_picture(pool, tmp_path):
    """mirror_sample of a scanpath = the sample the pipeline makes from the left-right flipped picture and gaze (x -> w - x)."""
    import pysaliency
    from pysaliency.datasets import ScanpathFixations, Scanpaths

    from canvit.gaze.data import GRID, mirror_sample
    from canvit.scanpath.data import pixel_to_scene
    for name in ("A", "B"):
        st = pysaliency.read_hdf5(str(pool / name / "stimuli.hdf5"))
        sp = pysaliency.read_hdf5(str(pool / name / "fixations.hdf5")).scanpaths
        d = tmp_path / name
        d.mkdir()
        files = []
        for i, f in enumerate(st.filenames):
            files.append(str(d / f"{i}.png"))
            Image.open(f).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(files[-1])
        w = st.sizes[0][1]
        L = np.asarray(sp.length)
        pysaliency.FileStimuli(files).to_hdf5(str(d / "stimuli.hdf5"))
        ScanpathFixations(Scanpaths(xs=[w - np.asarray(sp.xs[i][:n]) for i, n in enumerate(L)],
                                    ys=[np.asarray(sp.ys[i][:n]) for i, n in enumerate(L)], ts=[np.arange(n) for n in L],
                                    n=np.asarray(sp.n), subject=np.asarray(sp.subject),
                                    scanpath_attributes={k: np.asarray(sp.scanpath_attributes[k]) for k in ("split", "picture", "order")})
                          ).to_hdf5(str(d / "fixations.hdf5"))
    plain, flipped = _task(pool).dataset(0, "train"), _task(tmp_path).dataset(0, "train")
    plain_b, flipped_b = _task(pool).dataset(1, "train"), _task(tmp_path).dataset(1, "train")
    n_cells = 0
    for a, b in ((plain, flipped), (plain_b, flipped_b)):
        for k in range(len(a)):
            m, f = mirror_sample(a[k]), b[k]
            assert torch.allclose(m["image"], f["image"], atol=1e-4)
            for key in ("fix", "places", "content"):
                assert torch.allclose(m[key], f[key], atol=1e-5), key
            # the target is the cell of the fixation's PIXEL centre; where that centre lies on a cell border, the two
            # pictures may round to different sides (a tie of the pixel -> cell rule, not of the mirroring)
            i = int(b.indices[k])
            px = torch.tensor(np.floor(b.data.xy(i, b.max_fix)) + 0.5, dtype=torch.float32)
            u = (pixel_to_scene(px, hw=b.data.size(i), scene=b.scene)[:, 0] + 1) / 2 * GRID
            on_edge = (u - torch.round(u)).abs() < 1e-4
            assert torch.equal(m["cell"][~on_edge], f["cell"][~on_edge])
            n_cells += int((~on_edge).sum())
            assert bool(m["mirror"]) and not bool(f["mirror"])
            back = mirror_sample(m)
            assert torch.equal(back["image"], a[k]["image"]) and torch.equal(back["cell"], a[k]["cell"])
    assert n_cells > 50


def test_mirrored_rows_get_mirrored_tables_and_the_order_only_adds_coins(pool):
    from canvit.gaze.data import GRID, EpochOrder, collate, mirror_sample
    task = _task(pool)
    d = task.dataset(0, "train")
    plain = collate([d[k] for k in range(4)])
    mixed = collate([mirror_sample(d[k]) if k % 2 else d[k] for k in range(4)])
    for x, y in zip(task.cell_tables(plain), task.cell_tables(mixed)):
        assert torch.equal(x[0::2], y[0::2])
        assert torch.equal(x[1::2].view(-1, GRID, GRID).flip(-1).reshape(2, -1), y[1::2])
    n = 50
    for epoch_start in (0, 7):  # start_step 7 of 12 per epoch: epoch 0, skip 7 batches of 4
        a = list(EpochOrder(n, batch_size=4, seed=3, start_step=epoch_start))
        b = list(EpochOrder(n, batch_size=4, seed=3, start_step=epoch_start, mirror=True))
        assert a == np.random.default_rng((3, 0)).permutation(n)[epoch_start * 4:].tolist()  # unchanged without mirror
        assert [k % n for k in b] == a and 0 < sum(k >= n for k in b) < len(b)


def test_a_test_only_set_gets_a_leave_one_picture_out_centre_bias(pool):
    """OSIE-like set (no training pictures): picture p's centre bias is the KDE of the OTHER pictures' fixations, scored per picture."""
    from contextlib import nullcontext

    from canvit.gaze.centre_bias import CentreBias, LeaveOnePictureOut, _cell_log_prob, _density
    from canvit.gaze.data import GRID, collate
    rng = np.random.default_rng(1)
    rel, pic = rng.uniform(0.2, 0.8, (300, 2)), np.repeat(np.arange(10), 30)
    cb, loo = CentreBias(rel, pic), LeaveOnePictureOut(rel, pic)
    assert np.allclose(_cell_log_prob(cb.density, 60, 80, 224, GRID), cb.cell_log_prob(60, 80, 224, GRID))
    for p in (0, 7):
        others = np.clip((rel[pic != p] * 128).astype(int), 0, 127)
        hist = np.histogram2d(others[:, 1], others[:, 0], bins=128, range=[[0, 128]] * 2)[0]
        assert np.allclose(loo.density(p), _density(hist, loo.bandwidth, loo.eps))
        lp = loo.cell_log_prob(60, 80, 224, GRID, p)
        assert np.isclose(np.exp(lp[np.isfinite(lp)]).sum(), 1.0)
    assert not np.allclose(loo.cell_log_prob(60, 80, 224, GRID, 0), loo.cell_log_prob(60, 80, 224, GRID, 7))
    task = _task(pool, sets=("C",), eval_split="test")
    task.sets  # noqa: B018 -- builds the sets and their centre biases
    assert getattr(task.bias[0], "per_picture", False)
    model, _ = task.build_model(CPU)
    model.eval()
    d = task.dataset(0, "test")
    batch = collate([d[k] for k in range(len(d))])
    _, bias = task.cell_tables(batch)
    pics = batch["picture"].tolist()
    a, b = pics.index(0), pics.index(5)
    assert not torch.equal(bias[a], bias[b])  # each picture its own
    replay(task, model, batch, nullcontext())  # and the model scores it


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("cut", ["limit", "split"])
def test_a_resumed_run_ends_as_the_uninterrupted_one(pool, tmp_path, cut, mirror):
    """12 steps of 9 per epoch, interrupted after step 5: killed at step 8 (the time limit), or split in two jobs. Same
    training batches (and mirror coins), weights, optimizer and learning-rate schedule as without the interruption."""
    def go(where, n_steps=12, die_at=None):
        task, seen = _task(pool, max_steps=12, warmup_steps=3, mirror=mirror), []
        images = task.batch_images

        def batch_images(batch, device):
            if len(seen) == die_at:
                raise KeyboardInterrupt
            seen.append(list(zip(batch["set"].tolist(), batch["picture"].tolist(), batch["subject"].tolist(),
                                 batch["mirror"].tolist())))
            return images(batch, device)
        task.batch_images = batch_images
        run(task=task, spec=task.default_spec(),
            settings=RunSettings(n_steps=n_steps, max_steps=12, eval_every=5, ckpt_at_eval=True, keep_ckpts=1,
                                 log_every=1, grad_clip=1.0, amp=False, seed=0, device="cpu", tracker="none",
                                 resume=True, ckpt_dir=tmp_path / where))
        return seen

    whole = go("whole")
    assert len(whole) == 12 and whole[9:] != whole[:3]  # the second epoch has its own order
    if cut == "limit":
        with pytest.raises(KeyboardInterrupt):
            go("cut", die_at=8)
    else:
        assert go("cut", n_steps=5) == whole[:5]
    assert go("cut") == whole[5:]
    a, b = (torch.load(tmp_path / w / "step-12.pt", weights_only=False) for w in ("whole", "cut"))
    assert a["step"] == b["step"] == 12 and a["scheduler_state"] == b["scheduler_state"]
    for k, v in a["model_state"].items():
        assert torch.equal(v, b["model_state"][k]), k
    oa, ob = a["optimizer_state"], b["optimizer_state"]
    assert oa["param_groups"] == ob["param_groups"]
    for i, st in oa["state"].items():
        assert all(torch.equal(torch.as_tensor(v), torch.as_tensor(ob["state"][i][k])) for k, v in st.items())


def test_history_last_only_keeps_the_last_four_and_survives_a_restore(pool):
    past = torch.rand(2, 7, 2) * 2 - 1
    cut, full = history_maps(past, last_only=True), history_maps(past)
    assert torch.equal(cut, history_maps(past[:, -4:]))
    assert torch.equal(cut[:, :12], full[:, :12])  # distance / dx / dy of the last 4 as before
    assert not torch.allclose(cut[:, 12], full[:, 12]) and torch.allclose(cut[0, 13], torch.tensor(0.4))
    assert torch.equal(history_maps(past[:, :4], last_only=True), history_maps(past[:, :4]))  # nothing to cut
    task = _task(pool, history_last_only=True)
    model, _ = task.build_model(CPU)
    assert model.head.history_last_only
    again, _ = task.build_model(CPU, prior_model_config=task.model_config(model))
    assert again.head.history_last_only
    assert "history_last_only" not in task.model_config(_task(pool).build_model(CPU)[0])["head_kw"]


@pytest.mark.parametrize("finetune", [False, True])
def test_trains_end_to_end_and_restores(pool, tmp_path, finetune):
    task = _task(pool, backbone_lr=1e-5 if finetune else 0.0)
    spec = task.default_spec()
    assert spec.train_backbone is finetune
    built = {}
    build = task.build_model
    task.build_model = lambda *a, **kw: built.setdefault("m", build(*a, **kw))
    before = {k: v.clone() for k, v in build(CPU)[0].canvit.state_dict().items()}
    settings = RunSettings(n_steps=2, eval_every=2, log_every=1, grad_clip=1.0, amp=False, seed=0, device="cpu",
                           tracker="none")
    last = run(task=task, spec=spec, settings=settings)
    assert np.isfinite(last["total_loss"])
    after = built["m"][0].canvit.state_dict()
    assert any(not torch.equal(v, after[k]) for k, v in before.items()) is finetune
    task.build_model = build
    task.cfg.save_scores = tmp_path / "s.npz"
    task.cfg.save_maps = True
    model, head = task.build_model(CPU)
    out = task.evaluate(model=model, head=head, val_loader=task.build_val_loader(), device=CPU, step=0)
    z = np.load(tmp_path / "s.npz")
    d = task.sets
    assert len(z["logp"]) == sum(int((np.minimum(s.length[s.indices("val")], 5) - 1).sum()) for s in d)
    m = z["map"].astype(np.float64)  # each fixation's map: a distribution over cells that holds its own logp
    assert m.shape == (len(z["logp"]), 32 * 32)
    np.testing.assert_allclose(np.exp(m).sum(1), 1.0, atol=1e-2)
    assert (np.abs(m - z["logp"][:, None]) < 1e-2 * np.maximum(1, np.abs(z["logp"][:, None]))).any(1).all()
    assert out["ig"] == pytest.approx((out["ig_A"] + out["ig_B"]) / 2)
    json.dumps(task.model_config(model))


def test_a_seeded_run_starts_from_every_weight_of_another_gaze_run(pool, tmp_path):
    """Pretrain on set A (backbone tuned), then a run on set B with --cfg.seed-ckpt (exp54 INIT_GAZE): backbone and the
    whole head, incl. the centre bias's weight, are as saved when the first training batch arrives; the centre-bias MAP
    is B's own."""
    pre = _task(pool, sets=("A",), backbone_lr=1e-5, max_steps=2)
    run(task=pre, spec=pre.default_spec(),
        settings=RunSettings(n_steps=2, max_steps=2, eval_every=2, ckpt_at_eval=True, keep_ckpts=1, log_every=1,
                             grad_clip=1.0, amp=False, seed=0, device="cpu", tracker="none", ckpt_dir=tmp_path / "pre"))
    saved = torch.load(tmp_path / "pre" / "step-2.pt", weights_only=False)["model_state"]
    fresh = _task(pool, sets=("B",))
    assert any(not torch.equal(v, saved[k]) for k, v in fresh.build_model(CPU)[0].state_dict().items())
    task = _task(pool, sets=("B",), max_steps=2, seed_ckpt=tmp_path / "pre" / "step-2.pt")
    built, first = {}, {}
    build, images = task.build_model, task.batch_images
    task.build_model = lambda *a, **kw: built.setdefault("m", build(*a, **kw))

    def batch_images(batch, device):
        first.setdefault("state", {k: v.clone() for k, v in built["m"][0].state_dict().items()})
        return images(batch, device)
    task.batch_images = batch_images
    run(task=task, spec=task.default_spec(),
        settings=RunSettings(n_steps=2, max_steps=2, eval_every=2, log_every=1, grad_clip=1.0, amp=False, seed=0,
                             device="cpu", tracker="none", seed_ckpt=task.cfg.seed_ckpt, ckpt_dir=tmp_path / "ft"))
    assert first["state"].keys() == saved.keys()
    for k, v in first["state"].items():
        assert torch.equal(v, saved[k]), k
    assert [s.name for s in task.sets] == ["B"]


_MULTI = {"patcher_name": "foveated", "foveated_patcher": {  # as harness/tests/test_downstream_retina.py
    "fov": 50, "resolution": 64, "cmf_a": 0.5, "cart_patch_size": 5, "arch_flag": "doubleres", "rf_interp": "bilinear",
    "conditioning": {"mode": "film", "film": {"fourier": {"num_features": 256, "sigma": 4}}},
    "retinas": [[0.75, 32, 3, False], [2.2, 32, 3, False]]}}


class _MultiTask(_TinyTask):
    """A tiny 2-retina backbone, used through cfg.retina as in GazeRunTask.build_model."""

    def build_model(self, device, prior_model_config=None):
        torch.manual_seed(0)
        c = self.cfg
        model = CanViTForGaze(backbone_name="vits16", model_config=_MULTI, glimpse_grid_size=None,
                              head_kw={"history": c.history, "width": 16, "block_layers": 1, "levels": 2}).to(device)
        for p in model.head.parameters():
            p.data = p.data + 0.05 * torch.randn_like(p)
        use_retina(model, c.retina, "tiny")
        return model, model.head


def test_mixed_retinas_train_with_drawn_retinas_and_score_each_as_if_fixed(pool):
    """--cfg.retina mixed: nothing fixed, training runs (the engine draws a retina per scanpath), and evaluate gives
    each retina the score of a model fixed to it; ig = their mean."""
    task = _MultiTask(_task(pool, retina="mixed").cfg)
    model, head = task.build_model(CPU)
    patcher = model.canvit.patcher
    assert patcher.fixed_retina is None and mixed_retinas(model)
    last = run(task=task, spec=task.default_spec(), settings=RunSettings(
        n_steps=2, eval_every=2, log_every=1, grad_clip=1.0, amp=False, seed=0, device="cpu", tracker="none"))
    assert np.isfinite(last["total_loss"])
    out = task.evaluate(model=model, head=head, val_loader=task.build_val_loader(), device=CPU, step=0)
    names = patcher.retina_names
    assert out["ig"] == pytest.approx(np.mean([out[f"ig_{n}"] for n in names]))
    for n in names:
        fixed = _MultiTask(_task(pool, retina=n).cfg)
        m, h = fixed.build_model(CPU)
        one = fixed.evaluate(model=m, head=h, val_loader=fixed.build_val_loader(), device=CPU, step=0)
        assert one["ig"] == out[f"ig_{n}"] and one["ig_A"] == out[f"ig_A_{n}"]
    assert out[f"ig_{names[0]}"] != out[f"ig_{names[1]}"]
    task.cfg.save_scores = Path("unused.npz")
    with pytest.raises(ValueError, match="choose one with --cfg.retina"):
        task.evaluate(model=model, head=head, val_loader=task.build_val_loader(), device=CPU, step=0)


def test_mixed_needs_a_multi_retina_backbone(pool):
    with pytest.raises(ValueError, match="mixed needs a multi-retina backbone"):
        use_retina(_TinyTask(_task(pool).cfg).build_model(CPU)[0], "mixed", "tiny")

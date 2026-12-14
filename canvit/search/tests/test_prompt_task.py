"""Prompt-cued search through the real task and ``harness.run`` on CPU: a tiny random foveated ViT-S, synthetic
release-format batches (both prompt types), the text encoder replaced by fixed random vectors (it has its own
parity test). LR groups, the distill switch, the val keys, COCO-Search18 as the zero-shot test."""

from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from canvit.harness.run import RunSettings, run
from canvit.search.config import PromptConfig, SearchAugConfig, SearchConfig
from canvit.search.data import collate_search
from canvit.search.model import CanViTForVisualSearch
from canvit.search.task import SearchRunTask, resolve_cue

from .test_release import fake_release, fake_vp_release  # noqa: F401  (fixtures)
from .test_search_task import _FOVEATED, _MULTI, _rl

S, G = 224, 32  # scene px, canvas grid (as the class-cued tests)
TEACHER_DIM = 768  # = the prompt width: the cosine baseline compares the two


def _batch(b: int, seed: int) -> dict:
    """Release-format samples: half present (one box), half absent; every other trial with a visual prompt."""
    g = torch.Generator().manual_seed(seed)
    samples = []
    for i in range(b):
        box = torch.tensor([[-0.2, -0.1, 0.1, 0.2]]) + 0.1 * (i % 3) if i % 2 == 0 else torch.zeros(0, 4)
        vp = i % 4 < 2
        samples.append({"image": torch.randn(3, S, S, generator=g), "boxes": box, "present": torch.tensor(i % 2 == 0),
                        "text": f"thing {i % 5}", "band": torch.tensor(i % 6),
                        "vp_feat": torch.randn(14, 768, generator=g) if vp else torch.zeros(14, 768),
                        "vp_cov": torch.rand(14, generator=g) if vp else torch.zeros(14),
                        "vp_valid": torch.tensor(vp)})
    return collate_search(samples)


class _FakeTeacher:
    calls = 0

    def forward_norm_features(self, images):
        _FakeTeacher.calls += 1
        from canvit.core.backbone.vit import NormFeatures
        b = images.shape[0]
        return NormFeatures(patches=images.mean() + torch.randn(b, G * G, TEACHER_DIM), cls=torch.zeros(b, TEACHER_DIM))


@pytest.fixture(autouse=True)
def _no_real_teacher(monkeypatch):
    """Never the real DINOv3 teacher in these tests (its grid is not the tiny scene head's; HF cache): validation
    computes scene_cos whenever the model keeps a scene head (audit L2). A test may patch it again."""
    import canvit.core.teacher as teacher_mod
    monkeypatch.setattr(teacher_mod, "load_teacher", lambda *a, **k: _FakeTeacher())


class _TinyPromptTask(SearchRunTask):
    """Builds a random tiny model, feeds synthetic batches, fakes the text encoder."""

    backbone_config = _FOVEATED

    def _build_prompt_model(self, device, prior_model_config):
        torch.manual_seed(0)
        p = self.cfg.prompt
        keep_scene = p.distill_weight > 0 or p.eval_cosine_baseline or p.cosine_map
        kw = {"adaln": p.adaln, "tokens": p.tokens, "condition_heads": p.condition_heads,
              "scene_grid": G if keep_scene else None, "teacher_dim": TEACHER_DIM}
        if p.cosine_map:
            kw["cosine_map"] = list(p.cosine_init)
        model = CanViTForVisualSearch(backbone_name="vits16", model_config=self.backbone_config, n_classes=None,
                                      prompt_kw=kw, **self._head_kw())
        if keep_scene:
            model.scene["std"].set_stats(torch.randn(64, G * G, TEACHER_DIM))
        self.built = model
        return model.to(device)

    def _text_vectors(self, texts, device):
        return torch.stack([torch.randn(768, generator=torch.Generator().manual_seed(hash(t) % 1000))
                            for t in texts]).to(device)

    def build_loaders(self, *, world_size, rank):
        def endless():
            i = 0
            while True:
                yield _batch(4, seed=i)
                i += 1
        return endless(), [_batch(6, seed=100), _batch(6, seed=101)]

    def build_val_loader(self):
        return [_batch(6, seed=100), _batch(6, seed=101)]

    def _cs18_val_loader(self):  # the COCO-Search18 pass (cfg.eval_cs18) on other synthetic trials
        return [_batch(6, seed=200)]


def _cfg(**prompt) -> SearchConfig:
    return SearchConfig(dataset="release", prompt=PromptConfig(cue="prompt", **prompt), scene_size=S,
                        canvas_grid=G, n_timesteps=3, batch_size=4, eval_batch_size=6, num_workers=0,
                        head_width=16, head_block_layers=1, cond_dim=8, max_steps=4, warmup_steps=1,
                        device="cpu", amp=False, tracker="none", viz_every=0, model_repo="tiny",
                        aug=SearchAugConfig(crop=True), supervise="every")


def _run(task, n_steps=2):
    settings = RunSettings(n_steps=n_steps, eval_every=n_steps, log_every=1, grad_clip=1.0, amp=False, seed=0,
                           device="cpu", tracker="none")
    return run(task=task, spec=task.default_spec(), settings=settings)


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
def test_prompt_search_trains_and_validates(share):
    task = _TinyPromptTask(_cfg(visual_share=share), rl=_rl(reward="fractional"))
    last = _run(task)
    assert torch.isfinite(torch.tensor(last["total_loss"]))
    types = ["text"] if share == 0 else ["visual"] if share == 1 else ["text", "visual"]
    assert task._eval_prompt_types() == types
    assert task.best_metric == "found_cell_t2_policy"  # row 35: the last glimpse (n_timesteps 3)


def test_val_keys_per_prompt_type_and_band(tmp_path):
    import json
    cfg = replace(_cfg(visual_share=0.5, eval_cosine_baseline=True), eval_policies=("policy", "random"))
    task = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    model, head = task.build_model(torch.device("cpu"))
    joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))
    out = task.evaluate(model=model, head=head, val_loader=task.build_val_loader(), device=torch.device("cpu"),
                        step=0, joint=joint, run_dir=tmp_path)
    full = json.loads((tmp_path / "eval.jsonl").read_text().splitlines()[0])
    for ty in ("text", "visual"):
        assert f"{ty}/found_mean_policy" in out and f"{ty}/found_t2_policy_band10-99" in out
        assert f"{ty}/found_mean_random" in out  # listed in eval_policies
        assert f"{ty}/found_cos_t2_policy" in full
    assert out["found_mean_policy"] == pytest.approx((out["text/found_mean_policy"]
                                                      + out["visual/found_mean_policy"]) / 2)
    for ty in ("text", "visual"):  # the cell criterion (metric of record) is never below the strict one
        assert out[f"{ty}/found_cell_mean_policy"] >= out[f"{ty}/found_mean_policy"]
        assert f"{ty}/hit_cell_t2_policy" in out and f"{ty}/found_cos_cell_t2_policy" in full
        assert f"{ty}/found_cell_t2_policy_band10-99" in out
    assert out["found_cell_mean_policy"] == pytest.approx((out["text/found_cell_mean_policy"]
                                                           + out["visual/found_cell_mean_policy"]) / 2)
    # the visual pass sees only the trials with a visual prompt (i % 4 < 2: 8 of 12 here), the text pass all 12
    assert sum(v for k, v in full.items() if k.startswith("text/n_trials_band")) == 12
    assert sum(v for k, v in full.items() if k.startswith("visual/n_trials_band")) == 8
    # the prompt-mode default: the policy rule only, never an automatic random pass (owner 2026-11-26)
    plain = _TinyPromptTask(_cfg(visual_share=0.5), rl=_rl(reward="fractional"))
    assert plain.cfg.eval_policies == ("policy",)
    pjoint = plain.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                                generator=torch.Generator().manual_seed(0))
    for step in (0, 4):  # the first validation and max_steps
        out2 = plain.evaluate(model=model, head=head, val_loader=plain.build_val_loader(), device=torch.device("cpu"),
                              step=step, joint=pjoint)
        assert not any("random" in k for k in out2) and "found_mean_policy" in out2
    with pytest.raises(ValueError, match="no fixation rule"):  # no policy, no listed rule
        plain.evaluate(model=model, head=head, val_loader=plain.build_val_loader(), device=torch.device("cpu"), step=0)


def test_lr_groups():
    from canvit.harness.loop import apply_requires_grad
    from canvit.harness.optim import build_optimizer_and_scheduler
    for lrs, want in (({}, (4e-4, 4e-4, 4e-4)),  # the prompt recipe's peak LR (audit D6; was 1e-4)
                      ({"backbone_lr": 1e-5, "head_lr": 3e-4, "policy_lr": 2e-4}, (1e-5, 3e-4, 2e-4))):
        task = _TinyPromptTask(_cfg(**lrs), rl=_rl())
        model, head = task.build_model(torch.device("cpu"))
        joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                                  generator=torch.Generator().manual_seed(0))
        spec = task.default_spec()
        assert spec.train_backbone and spec.task_grad_to_backbone and not spec.policy_grad_to_backbone
        apply_requires_grad(model=model, head=head, joint=joint, spec=spec)
        groups = task.trainable_param_groups(model=model, head=head, joint=joint, spec=spec)
        opt, _ = build_optimizer_and_scheduler(spec, groups)
        ids = [id(q) for g in groups.values() for q in g]
        assert len(ids) == len(set(ids)), "a parameter in two groups"
        trainable = {id(q) for q in list(model.parameters()) + list(joint.scorer.parameters()) if q.requires_grad}
        assert trainable == set(ids), "a trainable parameter in no group"
        # the prompt modules follow the trained backbone (audit D5; were in the head group), head_cond stays
        prompt_ids = {id(q) for q in model.prompt.parameters()}
        assert {id(q) for q in model.head_cond.parameters()} <= {id(q) for q in groups["head"]}
        assert {id(q) for q in model.canvit.parameters()} | prompt_ids == {id(q) for q in groups["backbone"]}
        by_name = dict(zip(spec.trainable_modules(), opt.param_groups))
        got = tuple(by_name[m]["initial_lr"] for m in ("backbone", "head", "policy"))
        assert got == pytest.approx(want)


def test_distill_off_never_touches_the_teacher(monkeypatch):
    import canvit.core.teacher as teacher_mod

    def boom(*a, **k):
        raise AssertionError("teacher loaded with distill_weight 0")
    monkeypatch.setattr(teacher_mod, "load_teacher", boom)
    last = _run(_TinyPromptTask(_cfg(distill_weight=0.0), rl=_rl(reward="fractional")))
    assert torch.isfinite(torch.tensor(last["total_loss"]))


def test_distill_on_calls_the_teacher_once_per_batch(monkeypatch):
    import canvit.core.teacher as teacher_mod
    monkeypatch.setattr(teacher_mod, "load_teacher", lambda *a, **k: _FakeTeacher())
    _FakeTeacher.calls = 0
    task = _TinyPromptTask(_cfg(distill_weight=0.1), rl=_rl(reward="fractional"))
    out = _run(task, n_steps=2)
    assert torch.isfinite(torch.tensor(out["total_loss"]))
    # 2 training batches + 2 validations (step 0 and the final weights, since 2026-11-26) x
    # (2 val batches + 1 COCO-Search18 batch, cfg.eval_cs18) x 2 prompt types (every pass runs the teacher on its rows)
    assert _FakeTeacher.calls == 2 + 2 * (4 + 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="autocast rule only differs on CUDA")
@pytest.mark.parametrize("amp", [True, False])
def test_teacher_dtype_follows_amp(amp):
    """Audit D9: the teacher runs under bf16 autocast only with AMP on; with --cfg.no-amp it runs in fp32."""
    import dataclasses
    seen = []

    class Rec:
        def forward_norm_features(self, images):
            seen.append(torch.is_autocast_enabled("cuda"))
            return _FakeTeacher().forward_norm_features(images.cpu())

    task = _TinyPromptTask(dataclasses.replace(_cfg(distill_weight=0.1), amp=amp), rl=_rl(reward="fractional"))
    task._teacher = Rec()

    class M:
        scene = {"std": staticmethod(lambda x: x)}
    task._teacher_scene(torch.zeros(2, 3, S, S, device="cuda"), M())
    assert seen == [amp]


def test_refusals():
    with pytest.raises(ValueError, match="at least one"):
        task = SearchRunTask(_cfg(adaln=False, tokens="none", condition_heads=False), rl=_rl())
        task._build_prompt_model(torch.device("cpu"), None)
    assert SearchRunTask(_cfg(), rl=_rl()).caps().supports_ddp  # the release: DDP tested (job 17581598)
    coco = SearchRunTask(replace(_cfg(), dataset="coco_search18"), rl=_rl())
    assert not coco.caps().supports_ddp
    with pytest.raises(RuntimeError, match="DDP"):
        coco.build_loaders(world_size=2, rank=0)
    with pytest.raises(ValueError, match="release"):
        SearchRunTask(replace(_cfg(), dataset="coco_search18"), rl=_rl()).build_loaders(world_size=1, rank=0)


def test_coco_zero_shot_test_with_prompts(fake_cs18, fake_vp_release):  # noqa: F811
    """harness.evaluate's path on COCO-Search18 with cue='prompt': text = the category name, visual = the
    release's vp_test prompt of the category; keys per prompt type."""
    root, _ = fake_cs18
    cfg = replace(_cfg(visual_share=0.5), dataset="coco_search18", data_root=root, release_dir=fake_vp_release,
                  eval_policies=("random",))
    task = _TinyPromptTask(cfg, rl=_rl())
    task.build_val_loader = SearchRunTask.build_val_loader.__get__(task)  # the real COCO val loader
    loader = task.build_val_loader()
    b = next(iter(loader))
    assert "vp_feat" in b and set(b["text"]) <= {"bottle", "bowl", "car", "chair", "clock", "cup", "fork",
                                                 "keyboard", "knife", "laptop"}
    assert b["vp_valid"].tolist() == [t in ("bottle", "bowl") for t in b["text"]]
    model, head = task.build_model(torch.device("cpu"))
    out = task.evaluate(model=model, head=head, val_loader=loader, device=torch.device("cpu"), step=0)
    assert "text/found_mean_random" in out and "visual/found_mean_random" in out


def test_prompt_tokens_train():
    """Prompt tokens without AdaLN through the real task: trains, the encoder (incl. the cell embeddings) is in the
    backbone group (it trains; audit D5, was the head group) and moves."""
    task = _TinyPromptTask(_cfg(visual_share=0.5, adaln=False, tokens="2x2"), rl=_rl(reward="fractional"))
    last = _run(task)
    assert torch.isfinite(torch.tensor(last["total_loss"]))
    trained = task.built
    model, head = task.build_model(torch.device("cpu"))
    assert not torch.equal(trained.prompt.encoder.cell_pos, model.prompt.encoder.cell_pos)
    joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))
    groups = task.trainable_param_groups(model=model, head=head, joint=joint, spec=task.default_spec())
    assert {id(q) for q in model.prompt.encoder.parameters()} <= {id(q) for q in groups["backbone"]}


def _frozen(spec):
    from canvit.harness.spec import BpttSpec
    return replace(spec, train_backbone=False, task_grad_to_backbone=False,
                   bptt=BpttSpec(mode="none", horizon=spec.bptt.horizon))


@pytest.mark.parametrize("frozen", [False, True])
def test_xattn_readout_trains(frozen):
    """--cfg.head xattn through the real task: trains with the backbone fine-tuned and frozen (the readout-only
    baseline: no AdaLN, no tokens -> the backbone stays bit-identical, the readout moves); its parameters are the
    head group; no FiLM head_cond is built."""
    prompt = dict(visual_share=0.5) if not frozen else dict(visual_share=0.5, adaln=False, tokens="none")
    task = _TinyPromptTask(replace(_cfg(**prompt), head="xattn", head_width=32), rl=_rl(reward="fractional"))
    spec = _frozen(task.default_spec()) if frozen else task.default_spec()
    settings = RunSettings(n_steps=2, eval_every=2, log_every=1, grad_clip=1.0, amp=False, seed=0, device="cpu",
                           tracker="none")
    last = run(task=task, spec=spec, settings=settings)
    assert torch.isfinite(torch.tensor(last["total_loss"]))
    trained = task.built
    fresh, _ = task.build_model(torch.device("cpu"))  # the same seeded init
    from canvit.search.head import PromptQueryHead
    assert isinstance(fresh.head, PromptQueryHead) and fresh.head_cond is None
    same_bb = all(torch.equal(a, b) for a, b in zip(trained.canvit.state_dict().values(),
                                                     fresh.canvit.state_dict().values()))
    assert same_bb == frozen
    assert not all(torch.equal(a, b) for a, b in zip(trained.head.state_dict().values(),
                                                     fresh.head.state_dict().values()))
    joint = task.build_policy(fresh, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))
    groups = task.trainable_param_groups(model=fresh, head=fresh.head, joint=joint, spec=spec)
    assert {id(q) for q in fresh.head.parameters()} <= {id(q) for q in groups["head"]}


def test_xattn_readout_refusals():
    with pytest.raises(ValueError, match="query"):
        _TinyPromptTask(replace(_cfg(condition_heads=False), head="xattn"), rl=_rl()).build_model(torch.device("cpu"))
    with pytest.raises(ValueError, match="Dropout2d"):
        _TinyPromptTask(replace(_cfg(), head="xattn", dropout=0.1), rl=_rl()).build_model(torch.device("cpu"))
    from canvit.search.model import CanViTForVisualSearch
    with pytest.raises(ValueError, match="prompt-cued"):
        CanViTForVisualSearch(backbone_name="vits16", model_config=_FOVEATED, n_classes=3, kind="xattn")


@pytest.mark.parametrize("rows", ["no_visual", "no_text"])
@pytest.mark.parametrize("ddp", [False, True])
@pytest.mark.parametrize("variant", ["tokens_cosine", "tokens_xattn_readout"])
def test_ddp_every_trainable_parameter_gets_a_grad(rows, ddp, variant):
    """Under DDP (``_ddp``) every trainable parameter of the model and the scorer has a grad tensor after the step's
    backward, also those this batch does not use (a batch without visual rows / without text rows; the kept scene
    head of the cosine baseline): the harness all-reduces only grads that are not None, rank by rank. Single GPU:
    unchanged, such parameters keep grad None."""
    cfg = (_cfg(visual_share=0.5, eval_cosine_baseline=True) if variant == "tokens_cosine"
           else replace(_cfg(visual_share=0.5), head="xattn", head_width=32))

    class _Task(_TinyPromptTask):
        def build_loaders(self, *, world_size, rank):
            self._ddp = ddp

            def endless():
                while True:
                    b = _batch(4, seed=0)
                    b["vp_valid"] = torch.full((4,), rows == "no_text")
                    if rows == "no_text":
                        b["vp_feat"], b["vp_cov"] = torch.randn(4, 14, 768), torch.rand(4, 14) + 0.1
                    yield b
            return endless(), []

    task = _Task(cfg, rl=_rl(reward="fractional"))
    settings = RunSettings(n_steps=1, eval_every=0, log_every=1, grad_clip=1.0, amp=False, seed=0, device="cpu",
                           tracker="none")
    run(task=task, spec=task.default_spec(), settings=settings)
    params = dict(task.built.named_parameters()) | {f"scorer.{k}": v for k, v in task._joint.scorer.named_parameters()}
    missing = [k for k, p in params.items() if p.requires_grad and p.grad is None]
    unused = "prompt.encoder.visual.weight" if rows == "no_visual" else "prompt.encoder.text.weight"
    if ddp:
        assert missing == []
    else:
        assert unused in missing


def test_prompt_mode_with_all_retinas(tmp_path):
    """--cfg.retina all in prompt mode: trains; validation runs every retina with the prompt types inside:
    eval.jsonl holds <retina>/<type>/<key>; the plain keys (and so best.pt's found_mean_policy) are the mean over
    the retinas of the mean over the types."""
    import json

    class _Multi(_TinyPromptTask):
        backbone_config = _MULTI

    task = _Multi(replace(_cfg(visual_share=0.5), retina="all", eval_policies=("policy", "random")),
                  rl=_rl(reward="fractional"))
    last = _run(task)
    assert torch.isfinite(torch.tensor(last["total_loss"]))
    model, joint = task.built, task._joint
    patcher = model.canvit.patcher
    names = patcher.retina_names
    assert len(names) == 2 and patcher.fixed_retina is None
    model.canvit.eval()
    out = task.evaluate(model=model, head=model.head, val_loader=task.build_val_loader(), device=torch.device("cpu"),
                        step=1, joint=joint, run_dir=tmp_path)
    assert patcher._active_retinas is None
    row = [json.loads(line) for line in open(tmp_path / "eval.jsonl")][-1]
    for k in ("found_mean_policy", "found_t2_policy", "text/found_mean_policy", "visual/found_t2_random"):
        per = [row[f"{n}/{k}"] for n in names]
        assert row[k] == pytest.approx(sum(per) / len(per)), k
    for n in names:
        assert row[f"{n}/found_mean_policy"] == pytest.approx(
            (row[f"{n}/text/found_mean_policy"] + row[f"{n}/visual/found_mean_policy"]) / 2)
    assert out["found_mean_policy"] == pytest.approx(row["found_mean_policy"])
    assert f"{names[0]}/found_mean_policy" in out and f"{names[1]}/found_t2_policy" in out
    assert row[f"{names[0]}/text/loss_t0_random"] != row[f"{names[1]}/text/loss_t0_random"]


_STAGE2 = dict(saccade_cost="log", saccade_cost_weight=1.0, saccade_cost_beta_mode="conditioned",
               saccade_cost_beta_eval=0.3, reward="terminal")


def test_prompt_mode_with_a_beta_conditioned_saccade_cost():
    """The saccade cost (stage 2) in prompt mode: each trial draws its beta, appended to the policy's FiLM input
    after the (detached) prompt vector's projection; trains and validates (eval beta). Without policy
    conditioning it is refused (beta has nowhere to go)."""
    from canvit.harness.policy.joint import BETA_FEATURES
    task = _TinyPromptTask(_cfg(visual_share=0.5), rl=_rl(**_STAGE2))
    last = _run(task)
    assert torch.isfinite(torch.tensor(last["total_loss"]))
    model, joint = task.built, task._joint
    assert joint.saccade_cost.conditioned and joint.scorer.film_cond_dim == 8 + BETA_FEATURES
    b = _batch(4, seed=3)
    bound = task.bind(b, torch.device("cpu"), model=model, head=model.head)
    cond = bound.policy_cond()
    assert bound.saccade_beta.shape == (4,) and cond.shape == (4, 8 + BETA_FEATURES)
    assert torch.equal(cond[:, :8], joint.scorer.prompt_cond(bound.cue().vec))
    eval_cond = task._policy_cond(model, bound.cue())
    assert torch.allclose(eval_cond[:, 8:], joint.saccade_cost.features(torch.full((4,), 0.3)))
    with pytest.raises(ValueError, match="FiLM-conditioned"):
        t2 = _TinyPromptTask(_cfg(visual_share=0.5, condition_policy=False), rl=_rl(**_STAGE2))
        m2, _ = t2.build_model(torch.device("cpu"))
        t2.build_policy(m2, device=torch.device("cpu"), canvas_grid=G, generator=torch.Generator().manual_seed(0))


def test_train_length_distribution_seeded_by_seed_and_step():
    """Training glimpse count (owner 2026-11-26): canvit's distill paradigm unchanged (chunks of 2, continue 0.5
    after each: P(n = 2k) = 0.5^k, mean 4, no cap, also past n_timesteps); a pure function of (seed, step) that
    leaves the global random alone; a fixed --cfg.prompt.train-timesteps."""
    import collections
    import random
    task = _TinyPromptTask(replace(_cfg(), n_timesteps=10), rl=_rl())
    m = 20000
    counts = collections.Counter(task._train_length(s) for s in range(m))
    assert all(n % 2 == 0 and n >= 2 for n in counts) and max(counts) > 10  # no cap at n_timesteps
    for k in range(1, 6):
        assert abs(counts[2 * k] / m - 0.5 ** k) < 0.012, (2 * k, counts[2 * k])
    mean = sum(n * c for n, c in counts.items()) / m
    assert abs(mean - 4.0) < 0.1
    assert [task._train_length(s) for s in range(50)] == [task._train_length(s) for s in range(50)]
    other = _TinyPromptTask(replace(_cfg(), seed=1), rl=_rl())
    assert [task._train_length(s) for s in range(50)] != [other._train_length(s) for s in range(50)]
    state = random.getstate()
    task._train_length(3)
    assert random.getstate() == state  # the global random is left alone
    fixed = _TinyPromptTask(_cfg(train_timesteps=2), rl=_rl())
    assert {fixed._train_length(s) for s in range(100)} == {2}
    with pytest.raises(ValueError, match="train-timesteps"):
        _cfg(train_timesteps=0)
    assert task.cfg.n_timesteps == 10 and task.default_spec().bptt.continue_prob is None  # validation's length


def test_train_length_reaches_the_engine_and_resumes():
    """bind() hands the step's length to the engine (n_glimpses of the logged step); a resume continues the
    (seed, step) sequence; the frozen spec ('none') uses it too; validation still runs n_timesteps."""
    from types import SimpleNamespace

    def logged(task, spec, n_steps=3):
        seen = []
        orig = type(task).bind

        def bind(self, *a, **k):
            b = orig(self, *a, **k)
            seen.append(b.rollout_length)
            return b
        task.bind = bind.__get__(task)
        settings = RunSettings(n_steps=n_steps, eval_every=0, log_every=1, grad_clip=1.0, amp=False, seed=0,
                               device="cpu", tracker="none")
        last = run(task=task, spec=spec, settings=settings)
        return seen, last

    cfg = _cfg()  # n_timesteps 3: the drawn lengths (2, 4, 6, ...) exceed it, as they may
    task = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    seen, last = logged(task, task.default_spec())
    assert seen == [task._train_length(s) for s in range(3)] and len(set(seen)) > 1  # (n_glimpses: a running mean)
    frozen = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    seen_f, last_f = logged(frozen, _frozen(frozen.default_spec()))
    assert seen_f == seen
    resumed = _TinyPromptTask(cfg, rl=_rl())
    resumed.resume_start_step({}, SimpleNamespace(last_epoch=7))
    assert resumed._train_step == 7
    fixed = _TinyPromptTask(_cfg(train_timesteps=2), rl=_rl(reward="fractional"))
    seen_x, last_x = logged(fixed, fixed.default_spec(), n_steps=2)
    assert seen_x == [2, 2] and last_x["n_glimpses"] == 2


def test_train_length_one_is_refused_with_a_policy():
    """The engine refuses a 1-glimpse rollout when a policy trains (t0 carries no policy loss; n / (n - 1))."""
    task = _TinyPromptTask(_cfg(train_timesteps=1), rl=_rl(reward="fractional"))
    with pytest.raises(ValueError, match="at least 2 glimpses"):
        _run(task, n_steps=1)



def test_frozen_backbone_keeps_chunked_bptt(monkeypatch):
    """--spec.train-backbone False on prompt-cued search without AdaLN and prompt tokens keeps chunks of
    ``prompt.bptt_chunk`` (Jonathan 2026-12-04, the exp48 frozen arm: memory no longer grows with the episode
    length); with AdaLN or tokens, or without chunks, 'none' as before. One step over a 6-glimpse episode (3 chunks)
    from the same weights: the gradients equal mode 'none' up to fp32 summation order (measured 2e-7 of each
    tensor's max; later steps drift as far as after a 2e-7 nudge of 'none' itself, 2026-12-04), and the backbone
    records no graph."""
    from canvit.harness.cli import SpecOverrides, resolve_spec
    from canvit.search.task import BoundSearchTask
    over = SpecOverrides(train_backbone=False, task_grad_to_backbone=False)

    def spec_of(**kw):
        return resolve_spec(_TinyPromptTask(_cfg(**kw), rl=_rl()), "default", 4e-4, 1e-4, over)
    bptt = spec_of(adaln=False, tokens="none").bptt
    assert (bptt.mode, bptt.chunk_size) == ("chunked", 2)
    for kw in ({}, {"adaln": False, "tokens": "1x1"}, {"adaln": False, "tokens": "none", "bptt_chunk": None}):
        assert spec_of(**kw).bptt.mode == "none"

    def grads_of(mode):
        task = _TinyPromptTask(_cfg(adaln=False, tokens="none", train_timesteps=6), rl=_rl(reward="fractional"))
        spec = resolve_spec(task, "default", 4e-4, 1e-4, over)
        spec = replace(spec, bptt=replace(spec.bptt, mode=mode))
        grads, backbone_graph = [], []
        clip, fg = torch.nn.utils.clip_grad_norm_, BoundSearchTask.forward_glimpse

        def record(params, *a, **k):  # the model's clip call, then the policy's
            params = list(params)
            grads.append([q.grad.clone() for q in params if q.grad is not None])
            return clip(params, *a, **k)

        def forward_glimpse(self, **k):
            out = fg(self, **k)
            backbone_graph.append(out.readout.requires_grad or out.state.canvas.requires_grad)
            return out
        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", record)
        monkeypatch.setattr(BoundSearchTask, "forward_glimpse", forward_glimpse)
        settings = RunSettings(n_steps=1, eval_every=0, log_every=1, grad_clip=1.0, amp=False, seed=0, device="cpu",
                               tracker="none")
        run(task=task, spec=spec, settings=settings)
        monkeypatch.undo()
        return grads, backbone_graph

    g_none, _ = grads_of("none")
    g_chunk, backbone_graph = grads_of("chunked")
    assert len(backbone_graph) == 6 and not any(backbone_graph)
    assert len(g_none) == len(g_chunk) == 2
    for a, b in zip(g_none, g_chunk):
        assert len(a) == len(b) > 100
        for x, y in zip(a, b):
            assert ((x - y).abs().max() / x.abs().max().clamp_min(1e-30)).item() < 1e-5


def test_coco_test_part_text_and_category_options(fake_cs18):  # noqa: F811
    """Zero-shot test options (2026-12-06): --cfg.coco-part trainval reads train + valid pairs (default valid: the
    records as before); --cfg.coco-text replaces only the named categories' text; unknown categories and training
    with either option are refused; prompt-cued evaluation returns the per-category keys."""
    from canvit.search.data import coco_search18_classes, load_records, make_search_loaders, make_search_val_loader
    root, _ = fake_cs18
    cfg = replace(_cfg(visual_share=0.0), dataset="coco_search18", data_root=root, eval_policies=("random",))
    classes = coco_search18_classes(root)
    valid = load_records(cfg, "valid", classes)
    assert make_search_val_loader(cfg)[0].dataset.records == valid
    tv = make_search_val_loader(replace(cfg, coco_part="trainval"))[0].dataset.records
    assert tv == load_records(cfg, "train", classes) + valid and len(tv) == 20
    mapped = make_search_val_loader(replace(cfg, coco_text={"bottle": "glass bottle"}))[0].dataset.records
    assert [r.text for r in mapped] == [("glass bottle" if r.text == "bottle" else r.text) for r in valid]
    assert [r.target for r in mapped] == [r.target for r in valid] and any(r.text == "glass bottle" for r in mapped)
    with pytest.raises(ValueError, match="not COCO-Search18 categories"):
        make_search_val_loader(replace(cfg, coco_text={"bottles": "x"}))
    class_cued = replace(cfg, prompt=PromptConfig())
    for bad in (dict(coco_part="trainval"), dict(coco_text={"tv": "television"})):
        with pytest.raises(ValueError, match="evaluation"):
            make_search_loaders(replace(class_cued, **bad))
    task = _TinyPromptTask(replace(cfg, coco_part="trainval"), rl=_rl())
    task.build_val_loader = SearchRunTask.build_val_loader.__get__(task)  # the real COCO val loader
    model, head = task.build_model(torch.device("cpu"))
    out = task.evaluate(model=model, head=head, val_loader=task.build_val_loader(), device=torch.device("cpu"),
                        step=0)
    assert sum(out[f"text/n_trials_cat{c.replace(' ', '_')}"] for c in classes) == 20
    assert "text/found_cell_t2_random_catbottle" in out


@pytest.mark.parametrize("prompt, frozen", [
    ({}, False),                                 # exp48-ft: backbone fine-tuned
    ({"adaln": False, "tokens": "none"}, True),  # exp48-frozen: no gradient reaches the backbone
    ({"adaln": True}, True),                     # frozen backbone, but the AdaLN gets gradients through it
])
def test_search_leaves_the_backbone_block0_default(prompt, frozen):
    """Block 0's math kernel is the backbone's own default since 2026-12-07 (``MATH_SDPA_BLOCKS``), active exactly
    when gradients pass through it (``SelfAttention._sdpa``; routing tested in core and harness). The search task
    set it itself before (D5); it must no longer touch it, in any of the three cases that set it differently."""
    from canvit.core.backbone.vit import MATH_SDPA_BLOCKS
    task = _TinyPromptTask(_cfg(**prompt), rl=_rl())
    model, head = task.build_model(torch.device("cpu"))
    joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))
    spec = _frozen(task.default_spec()) if frozen else task.default_spec()
    task.trainable_param_groups(model=model, head=head, joint=joint, spec=spec)
    flags = [b.attn.math_sdpa for b in model.canvit.backbone.blocks]
    assert MATH_SDPA_BLOCKS == (0,)
    assert flags == [True] + [False] * (len(flags) - 1)


def test_prompt_modules_in_the_backbone_group():
    """--cfg.prompt.optim-group backbone: the prompt modules (``model.prompt``) train with the backbone's LR, the
    FiLM ``head_cond`` stays with the heads, every trainable parameter is in exactly one group (D5 option 2a, the
    setup of the exp48-ft 2000-step check, job 17790550); with a frozen backbone it is refused."""
    from canvit.harness.loop import apply_requires_grad
    from canvit.harness.optim import build_optimizer_and_scheduler
    task = _TinyPromptTask(_cfg(optim_group="backbone", backbone_lr=1e-5, head_lr=4e-4), rl=_rl())
    model, head = task.build_model(torch.device("cpu"))
    joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))
    spec = task.default_spec()
    apply_requires_grad(model=model, head=head, joint=joint, spec=spec)
    groups = task.trainable_param_groups(model=model, head=head, joint=joint, spec=spec)
    ids = [id(q) for g in groups.values() for q in g]
    assert len(ids) == len(set(ids)), "a parameter in two groups"
    trainable = {id(q) for q in list(model.parameters()) + list(joint.scorer.parameters()) if q.requires_grad}
    assert trainable == set(ids), "a trainable parameter in no group"
    prompt_ids = {id(q) for q in model.prompt.parameters() if q.requires_grad}
    assert prompt_ids and prompt_ids <= {id(q) for q in groups["backbone"]}
    assert {id(q) for q in model.head_cond.parameters()} <= {id(q) for q in groups["head"]}
    opt, _ = build_optimizer_and_scheduler(spec, groups)
    lr_of = {id(q): g["initial_lr"] for g in opt.param_groups for q in g["params"]}
    assert all(lr_of[i] == pytest.approx(1e-5) for i in prompt_ids)
    with pytest.raises(ValueError, match="needs a trained backbone"):
        task.trainable_param_groups(model=model, head=head, joint=joint, spec=_frozen(spec))


def test_prompt_modules_follow_the_backbone_by_default():
    """Audit D5 (2026-12-11): optim groups None = the backbone's group when it trains, the heads' when frozen."""
    from canvit.harness.loop import apply_requires_grad
    task = _TinyPromptTask(_cfg(), rl=_rl())
    assert task.cfg.prompt.optim_group is None and task.cfg.prompt.scene_optim_group is None
    model, head = task.build_model(torch.device("cpu"))
    joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))
    prompt_ids = lambda: {id(q) for q in model.prompt.parameters() if q.requires_grad}  # noqa: E731
    for spec, group in ((task.default_spec(), "backbone"), (_frozen(task.default_spec()), "head")):
        apply_requires_grad(model=model, head=head, joint=joint, spec=spec)
        groups = task.trainable_param_groups(model=model, head=head, joint=joint, spec=spec)
        assert prompt_ids() and prompt_ids() <= {id(q) for q in groups[group]}


# --- the training-free active baseline (row 11, Jonathan 2026-12-07: version (a) only) ---------------------------
def _pretraining_source():
    """A REAL tiny pretraining model (the producer ``from_pretrained_backbone`` reads) with a grid-G scene head."""
    from dataclasses import fields

    from canvit.core.backbone import create_backbone
    from canvit.core.model.base.config import rebuild_canvit_config
    from canvit.core.model.pretraining.impl import CanViTForPretraining, CanViTForPretrainingConfig

    base = rebuild_canvit_config(_FOVEATED)
    cfg = CanViTForPretrainingConfig(**{f.name: getattr(base, f.name) for f in fields(base)}, teacher_dim=TEACHER_DIM)
    torch.manual_seed(1)
    pre = CanViTForPretraining(backbone=create_backbone("vits16"), cfg=cfg, backbone_name="vits16",
                               canvas_patch_grid_sizes=[G])
    pre.scene_standardizers[str(G)].set_stats(torch.randn(64, G * G, TEACHER_DIM))
    pre.glimpse_grid_size = None  # load_pretraining sets it from the checkpoint; the tiny tests use none
    return pre


class _CheckpointLikeTask(_TinyPromptTask):
    """A prompt-cued model built from the pretraining source WITHOUT a scene head (as exp48-frozen's checkpoint);
    ``_scene_source`` hands the same source to the cosine baseline."""

    def _build_prompt_model(self, device, prior_model_config):
        from canvit.search import model as model_mod
        p = self.cfg.prompt
        kw = {"adaln": p.adaln, "tokens": p.tokens, "condition_heads": p.condition_heads, "scene_grid": None}
        orig = model_mod.load_pretraining
        model_mod.load_pretraining = lambda repo: self.source
        try:
            model = CanViTForVisualSearch.from_pretrained_backbone("src", n_classes=None, prompt_kw=kw,
                                                                   **self._head_kw())
        finally:
            model_mod.load_pretraining = orig
        return model.to(device)

    def _scene_source(self):
        return self.source


def test_cosine_baseline_attaches_the_source_scene_head_and_greedy_cos_follows_the_cosine_map():
    cfg = replace(_cfg(eval_cosine_baseline=True, condition_heads=True), eval_policies=("policy", "greedy_cos",
                                                                                         "random", "greedy_cos_revisit"))
    task = _CheckpointLikeTask(cfg, rl=_rl(reward="fractional"))
    task.source = _pretraining_source()
    dev = torch.device("cpu")
    model, head = task.build_model(dev)
    assert model.scene is None  # as the frozen checkpoint
    joint = task.build_policy(model, device=dev, canvas_grid=G, generator=torch.Generator().manual_seed(0))
    out = task.evaluate(model=model, head=head, val_loader=task.build_val_loader(), device=dev, step=0, joint=joint)
    # the scene head + standardizer are the source's, exactly
    src = task.source
    for name, mod in (("norm", src.scene_patches_head["norm"]), ("proj", src.scene_patches_head["proj"]),
                      ("std", src.scene_standardizers[str(G)])):
        for k, v in mod.state_dict().items():
            assert torch.equal(model.scene[name].state_dict()[k], v), (name, k)
    T = cfg.n_timesteps
    for p in ("policy", "greedy_cos", "random", "greedy_cos_revisit"):
        for t in range(T):
            assert f"found_cos_cell_t{t}_{p}" in out and 0.0 <= out[f"presence_auc_cos_t{t}_{p}"] <= 1.0
        assert f"hit_t{T - 1}_{p}" in out and f"presence_auc_t{T - 1}_{p}" in out  # the head's AUC, to compare
    # all rules share t0 (the centred glimpse): the same cosine guess and presence score there
    assert out["found_cos_t0_greedy_cos"] == out["found_cos_t0_random"] == out["found_cos_t0_policy"]
    assert out["presence_auc_cos_t0_greedy_cos"] == out["presence_auc_cos_t0_random"]

    # greedy_cos steers on the cosine map (its max = cos_max), greedy on the heatmap
    batch = task.build_val_loader()[0]
    targets = resolve_cue(model, task._cue_of(batch, dev, model, "text"))
    seen: list = []
    greedy = task._greedy(G)

    def spy(sel, ctx, m, visited):
        seen.append(m)
        return greedy(sel, ctx, m, visited)

    kw = dict(model=model, images=batch["image"], targets=targets, boxes=batch["boxes"], T=T, cg=G, amp=nullcontext())
    _, _, chk = task._rollout_metrics(**kw, choose=spy, choose_on_cosine=True)
    assert len(seen) == T - 1
    for t, m in enumerate(seen):
        assert torch.equal(m.flatten(1).max(-1).values, chk["cos_max"][t])
    seen.clear()
    rec: list = []
    task._viz_index = lambda boxes: torch.arange(boxes.shape[0])
    task._viz_capture = lambda model, **k: k["logits"]
    task._rollout_metrics(**kw, choose=spy, record=rec)
    assert all(torch.equal(m, r) for m, r in zip(seen, rec))

    # a backbone that moved (trained) is refused: the source's scene head would not fit it
    model2, head2 = task.build_model(dev)
    with torch.no_grad():
        next(model2.canvit.parameters()).add_(1e-3)
    with pytest.raises(ValueError, match="weights differ from tiny"):
        task.evaluate(model=model2, head=head2, val_loader=task.build_val_loader(), device=dev, step=0, joint=joint)
    # greedy_cos without the cosine baseline is refused at config time
    with pytest.raises(ValueError, match="greedy_cos"):
        replace(_cfg(), eval_policies=("greedy_cos",))
    with pytest.raises(ValueError, match="greedy_cos"):
        replace(_cfg(), eval_policies=("greedy_cos_revisit",))


def test_greedy_revisit_may_fixate_a_visited_cell():
    """``greedy_cos`` skips visited cells; ``greedy_cos_revisit`` takes the argmax wherever it is."""
    from types import SimpleNamespace
    task = SearchRunTask(_cfg(), rl=_rl())
    sel = SimpleNamespace(view_scales=lambda **k: (torch.ones(1), None))
    m = torch.zeros(1, G, G)
    m[0, 1, 2] = 5.0  # the max, already visited
    m[0, 0, 0] = 1.0  # the best unvisited cell
    visited = torch.zeros(1, G * G, dtype=torch.bool)
    visited[0, 1 * G + 2] = True
    c = (torch.arange(G, dtype=torch.float32) + 0.5) * (2.0 / G) - 1.0
    vp = task._greedy(G)(sel, SimpleNamespace(rollout_scales=None), m, visited)
    assert torch.equal(vp.centers[0], torch.stack([c[0], c[0]]))
    vp = task._greedy(G, revisit=True)(sel, SimpleNamespace(rollout_scales=None), m, visited)
    assert torch.equal(vp.centers[0], torch.stack([c[1], c[2]]))


def test_roc_auc_equals_the_pairwise_count_with_ties():
    from canvit.search.loss import roc_auc
    g = torch.Generator().manual_seed(0)
    s = torch.randint(0, 6, (200,), generator=g).float()  # many ties
    y = torch.rand(200, generator=g) < 0.4
    pos, neg = s[y], s[~y]
    pairwise = ((pos[:, None] > neg[None]).double() + 0.5 * (pos[:, None] == neg[None]).double()).mean().item()
    assert roc_auc(s, y) == pytest.approx(pairwise, abs=1e-12)
    assert roc_auc(torch.arange(4.0), torch.tensor([False, False, True, True])) == 1.0
    import math
    assert math.isnan(roc_auc(torch.ones(3), torch.ones(3, dtype=torch.bool)))  # one class only


def test_cs18_val_keys_policy_only_and_switch(tmp_path):
    """cfg.eval_cs18 (default on): every validation of a prompt-cued release run with a learned policy also runs the
    COCO-Search18 pass, learned policy only, keys cs18/...; the release keys (and best_metric) are those of a run
    without it; off with the switch, and without a learned policy."""
    import json
    cfg = replace(_cfg(visual_share=0.5), eval_policies=("policy", "random"), cs18_val_part="valid")
    assert cfg.eval_cs18
    task = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    model, head = task.build_model(torch.device("cpu"))
    joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))
    kw = dict(model=model, head=head, val_loader=task.build_val_loader(), device=torch.device("cpu"), step=0)
    out = task.evaluate(**kw, joint=joint, run_dir=tmp_path / "on")
    off = _TinyPromptTask(replace(cfg, eval_cs18=False), rl=_rl(reward="fractional"))
    off._joint = task._joint  # build_policy's binding
    out_off = off.evaluate(**kw, joint=joint, run_dir=tmp_path / "off")
    cs = {k: v for k, v in out.items() if k.startswith("cs18/")}
    assert {k: v for k, v in out.items() if k not in cs} == out_off  # the release val is untouched
    for ty in ("text", "visual"):
        assert f"cs18/{ty}/found_cell_mean_policy" in cs and f"cs18/{ty}/found_t2_policy" in cs
    assert "cs18/found_cell_mean_policy" in cs and not any("random" in k for k in cs)  # learned policy only
    assert cs["cs18/text/loss_t0_policy"] != out["text/loss_t0_policy"]  # other trials (a continuous value: the
    # tiny random model's found rates can be 0 on both sets)
    row = json.loads((tmp_path / "on" / "eval.jsonl").read_text())
    row_off = json.loads((tmp_path / "off" / "eval.jsonl").read_text())
    assert {k: v for k, v in row.items() if not k.startswith("cs18/")} == row_off
    assert row["cs18/found_cell_mean_policy"] == cs["cs18/found_cell_mean_policy"]
    assert not any(k.startswith("cs18/") for k in task.evaluate(**kw, joint=None) if k)  # no policy: no pass


def test_cs18_val_leaves_training_bit_identical():
    """Training with a COCO-Search18 pass at every validation (eval every step) ends with exactly the weights of a
    run without it: the pass is seeded inside the eval's forked RNG and touches no training state."""
    def train(on: bool):
        task = _TinyPromptTask(replace(_cfg(visual_share=0.5), eval_cs18=on), rl=_rl(reward="fractional"))
        settings = RunSettings(n_steps=3, eval_every=1, log_every=1, grad_clip=1.0, amp=False, seed=0,
                               device="cpu", tracker="none")
        last = run(task=task, spec=task.default_spec(), settings=settings)
        return last, {**task.built.state_dict(), **{f"policy.{k}": v for k, v in task._joint.state_dict().items()}}
    last_on, sd_on = train(True)
    last_off, sd_off = train(False)
    assert last_on["total_loss"] == last_off["total_loss"]
    def same(a, b, k):
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b), k
        elif isinstance(a, dict):
            assert a.keys() == b.keys(), k
            for j in a:
                same(a[j], b[j], f"{k}.{j}")
        else:
            assert a == b, k
    same(sd_on, sd_off, "")


def test_cs18_val_reads_the_real_coco_loader(fake_cs18, fake_vp_release):  # noqa: F811
    """The pass's loader is harness.evaluate's COCO-Search18 val loader from the run's (release) config: valid
    pairs, category names as text, the release's vp_test prompts; built once and kept."""
    root, _ = fake_cs18
    cfg = replace(_cfg(visual_share=0.5), data_root=root, release_dir=fake_vp_release, cs18_val_part="valid")
    task = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    loader = SearchRunTask._cs18_val_loader(task)
    assert SearchRunTask._cs18_val_loader(task) is loader
    b = next(iter(loader))
    assert "vp_feat" in b and "target" in b and set(b["text"]) <= {
        "bottle", "bowl", "car", "chair", "clock", "cup", "fork", "keyboard", "knife", "laptop"}
    task._cs18_val_loader = lambda: loader
    model, head = task.build_model(torch.device("cpu"))
    joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))
    out = task.evaluate(model=model, head=head, val_loader=task.build_val_loader(), device=torch.device("cpu"),
                        step=0, joint=joint)
    assert "cs18/text/found_mean_policy" in out and "cs18/visual/found_mean_policy" in out


def test_cosine_map_starts_as_the_zero_shot_map_and_trains():
    """--cfg.prompt.cosine-map: at init the heatmap logits are exactly w_h * c and the presence logit w_p * max(c) +
    b_p (c = the training-free baseline's cosine map); the policy reads c as a gated channel starting at 0; the run
    trains and validates (deploy rollout with the map) with finite losses; the scene head joins the backbone group
    and (w_h, w_p, b_p) the heads' when asked."""
    from canvit.core.policy.features import TASK_MAP
    cfg = _cfg(visual_share=0.5, cosine_map=True, cosine_init=(7.0, 3.0, -1.0, 5.0, 2.0, -0.5),
               scene_optim_group="backbone", cosine_centre="none",  # the plain map (centred: test below)
               eval_cosine_baseline=True)
    task = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    model, head = task.build_model(torch.device("cpu"))
    joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))
    groups = joint.scorer.frontend.groups
    assert groups[-1] == TASK_MAP and float(joint.scorer.frontend.gate[-1]) == 0.0
    assert joint.policy_selector.task_map
    b = _batch(6, seed=3)
    cue = resolve_cue(model, task._cue_of(b, torch.device("cpu"), model))
    x = torch.randn(6, G, G, model.canvit.canvas_dim)
    heat, pres = model.search_head(x, cue)
    c = model.cosine_map(x, cue)
    v = cue.visual
    assert v.any() and (~v).any()  # both prompt types in the batch, each with its own (w_h, w_p, b_p)
    wh, wp, bp = (torch.where(v, torch.tensor(a), torch.tensor(b)) for a, b in ((5.0, 7.0), (2.0, 3.0), (-0.5, -1.0)))
    assert torch.allclose(heat, wh[:, None, None] * c, atol=1e-6)
    assert torch.allclose(pres, wp * c.flatten(1).amax(-1) + bp, atol=1e-6)
    scene = model.scene["std"].destandardize(model.predict_scene(x).float())
    assert torch.allclose(c.flatten(1), torch.nn.functional.cosine_similarity(scene, cue.raw[:, None], dim=-1))
    pg = task.trainable_param_groups(model=model, head=head, joint=joint, spec=task.default_spec())
    ids = {k: {id(q) for q in v} for k, v in pg.items()}
    assert all(id(q) in ids["backbone"] for q in model.scene.parameters())
    assert id(model.cos_w) in ids["head"]
    task2 = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    last = _run(task2, n_steps=3)
    assert torch.isfinite(torch.tensor(last["total_loss"]))
    assert not torch.equal(task2.built.cos_w.detach(), torch.tensor([[7.0, 3.0, -1.0], [5.0, 2.0, -0.5]]))  # learn


def test_cosine_map_refusals():
    with pytest.raises(ValueError, match="cue prompt"):
        SearchConfig(prompt=PromptConfig(cosine_map=True))
    with pytest.raises(ValueError, match="xattn"):
        replace(_cfg(cosine_map=True), head="xattn")


def test_policy_residual_starts_as_softmax_of_the_weighted_cosine_map_and_trains():
    """--cfg.prompt.policy-residual (exp51b): the scorer's output conv starts at zero, so the policy's logits are
    exactly w_pi * c per row (w_pi by prompt type); training samples from them, deploy takes their argmax (= greedy on
    the cosine map, no inhibition of return), the figures' logits match; the run trains and the learned part moves.
    Off (default): no residual, the scorer's output conv keeps its random init."""
    from canvit.harness.rollout.eval_viewpoints import deploy_selector
    from canvit.harness.rollout.viewpoint import ViewpointType
    cfg = _cfg(visual_share=0.5, cosine_map=True, policy_residual=(4.0, 2.0))
    task = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    model, _ = task.build_model(torch.device("cpu"))
    joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))
    sel = joint.policy_selector
    assert sel.task_map_residual
    last = joint.scorer.head[-1]
    assert not last.weight.any() and not last.bias.any()
    b = _batch(6, seed=3)
    cue = resolve_cue(model, task._cue_of(b, torch.device("cpu"), model))
    v = cue.visual
    assert v.any() and (~v).any()
    state = model.init_state(batch_size=6, canvas_grid_size=G)
    state = type(state)(canvas=state.canvas + torch.randn_like(state.canvas), recurrent_cls=state.recurrent_cls,
                        policy_tokens=state.policy_tokens)
    from canvit.search.task import _canvas_hidden
    c = model.cosine_map(_canvas_hidden(model, state, G).float(), cue)
    w = torch.where(v, torch.tensor(2.0), torch.tensor(4.0))
    want = w[:, None] * c.flatten(1)
    for s in (sel, deploy_selector(joint)):
        ctx = s.start_rollout(t0_type=ViewpointType.FULL, batch_size=6, device=torch.device("cpu"))
        ctx.cond = lambda: task._policy_cond(model, cue)
        ctx.task_map = task._map_fn(model, lambda: cue)
        with torch.no_grad():
            vp = s.select(vp_type=ViewpointType.RANDOM, ctx=ctx, t=1, batch_size=6, device=torch.device("cpu"),
                          state=state)
        assert torch.allclose(s.last_aux["scores"], want, atol=1e-5)
        if s.mode == "argmax":  # deploy: the cosine map's argmax, revisits allowed
            assert torch.equal(s.last_aux["flat_idx"], c.flatten(1).argmax(-1))
            assert torch.allclose(vp.centers, s.vp_flat[c.flatten(1).argmax(-1)][:, :2])
    logits = task._policy_logits(model, joint, state, cue, torch.arange(6))
    assert torch.allclose(logits.flatten(1), want, atol=1e-5)
    task2 = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    out = _run(task2, n_steps=3)
    assert torch.isfinite(torch.tensor(out["total_loss"]))
    assert task2._joint.scorer.head[-1].weight.any()  # the residual learns
    off = _TinyPromptTask(_cfg(visual_share=0.5, cosine_map=True), rl=_rl(reward="fractional"))
    m2, _ = off.build_model(torch.device("cpu"))
    j2 = off.build_policy(m2, device=torch.device("cpu"), canvas_grid=G, generator=torch.Generator().manual_seed(0))
    assert not j2.policy_selector.task_map_residual and j2.scorer.head[-1].weight.any()
    with pytest.raises(ValueError, match="cosine-map"):
        _cfg(policy_residual=(4.0, 2.0))


def test_policy_residual_learn_starts_at_init_and_learns_w_pi():
    """--cfg.prompt.policy-residual-learn (exp51c): log w_pi per type is a scorer parameter (policy group) starting at
    log(policy_residual), so the policy starts exactly as the fixed-w_pi one; the policy loss moves it, eval.jsonl logs
    it. Without an init it is refused."""
    import json
    cfg = _cfg(visual_share=0.5, cosine_map=True, policy_residual=(4.0, 2.0), policy_residual_learn=True)
    task = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    model, _ = task.build_model(torch.device("cpu"))
    joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))
    lw = joint.scorer.residual_log_w
    assert any(p is lw for p in joint.policy_parameters())
    assert torch.allclose(lw.exp(), torch.tensor([4.0, 2.0]))
    b = _batch(6, seed=3)
    cue = resolve_cue(model, task._cue_of(b, torch.device("cpu"), model))
    w = task._residual_weight(cue)
    assert torch.allclose(w, torch.where(cue.visual, torch.tensor(2.0), torch.tensor(4.0)))
    assert w.requires_grad  # the policy loss reaches log w_pi
    task2 = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    out = _run(task2, n_steps=3)
    assert torch.isfinite(torch.tensor(out["total_loss"]))
    lw2 = task2._joint.scorer.residual_log_w.detach()
    assert not torch.allclose(lw2, torch.log(torch.tensor([4.0, 2.0])))  # it learns
    with pytest.raises(ValueError, match="policy-residual"):
        _cfg(cosine_map=True, policy_residual_learn=True)


def test_centre_cosine_inputs_projects_out_the_mean_patch_direction():
    """--cfg.prompt.cosine-centre (row 17 F2): the chosen rows' features and prompt lose their component along
    m = the standardizer's mean over positions (normalised); other rows and mode 'none' are untouched."""
    from canvit.search.model import centre_cosine_inputs
    g = torch.Generator().manual_seed(0)
    mean = torch.randn(10, 16, generator=g) + 3.0
    m = torch.nn.functional.normalize(mean.mean(0), dim=0)
    scene, raw = torch.randn(4, 5, 16, generator=g), torch.randn(4, 16, generator=g)
    visual = torch.tensor([True, False, True, False])
    s0, r0 = centre_cosine_inputs(scene, raw, visual, "none", mean)
    assert s0 is scene and r0 is raw
    s, r = centre_cosine_inputs(scene, raw, visual, "visual", mean)
    assert torch.allclose(s[visual] @ m, torch.zeros(2, 5), atol=1e-5)
    assert torch.allclose(r[visual] @ m, torch.zeros(2), atol=1e-5)
    assert torch.equal(s[~visual], scene[~visual]) and torch.equal(r[~visual], raw[~visual])
    p = torch.eye(16) - m[:, None] * m[None]
    assert torch.allclose(s[visual], scene[visual] @ p, atol=1e-5)  # = the projector P = I - m m^T
    s, r = centre_cosine_inputs(scene, raw, visual, "all", mean)
    assert torch.allclose(s @ m, torch.zeros(4, 5), atol=1e-5) and torch.allclose(r @ m, torch.zeros(4), atol=1e-5)
    with pytest.raises(ValueError, match="none / visual / all"):
        centre_cosine_inputs(scene, raw, visual, "text", mean)


@pytest.mark.parametrize("cosine_map", [False, True])
def test_cosine_centre_off_is_unchanged_and_visual_touches_only_picture_rows(tmp_path, cosine_map):
    """Default 'none' = the plain cosine (the model's map bit-equal to the formula); 'visual' leaves every text key of
    the val bit-identical (text rows are not centred) and changes the picture map."""
    import json
    from canvit.search.model import centre_cosine_inputs

    def val(mode, d):
        cfg = _cfg(visual_share=0.5, eval_cosine_baseline=True, cosine_map=cosine_map, cosine_centre=mode)
        task = _TinyPromptTask(replace(cfg, eval_policies=("policy", "greedy_cos")), rl=_rl(reward="fractional"))
        model, head = task.build_model(torch.device("cpu"))
        assert model.cosine_centre == mode
        joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                                  generator=torch.Generator().manual_seed(0))
        d.mkdir()
        task.evaluate(model=model, head=head, val_loader=task.build_val_loader(), device=torch.device("cpu"),
                      step=0, joint=joint, run_dir=d)
        return task, model, json.loads((d / "eval.jsonl").read_text().splitlines()[0])

    task, model, off = val("none", tmp_path / "off")
    if cosine_map:
        b = _batch(6, seed=3)
        cue = resolve_cue(model, task._cue_of(b, torch.device("cpu"), model))
        x = torch.randn(6, G, G, model.canvit.canvas_dim)
        scene = model.scene["std"].destandardize(model.predict_scene(x).float())
        assert torch.equal(model.cosine_map(x, cue).flatten(1),
                           torch.nn.functional.cosine_similarity(scene, cue.raw[:, None].float(), dim=-1))
        model.cosine_centre = "visual"
        s, r = centre_cosine_inputs(scene, cue.raw.float(), cue.visual, "visual", model.scene["std"].mean)
        c = model.cosine_map(x, cue).flatten(1)
        assert torch.allclose(c, torch.nn.functional.cosine_similarity(s, r[:, None], dim=-1))
        model.cosine_centre = "none"
    _, _, on = val("visual", tmp_path / "on")
    text = [k for k in off if k.startswith("text/") or k.startswith("cs18sel/text/")]
    assert text and all(off[k] == on[k] or (off[k] != off[k] and on[k] != on[k]) for k in text)  # nan == nan
    vis = [k for k in off if k.startswith("visual/") and ("loss" in k or "auc" in k)]
    assert any(off[k] != on[k] for k in vis), "centring the picture rows changed nothing"


def test_cosine_centre_trains_with_the_centred_map():
    """--cfg.prompt.cosine-centre visual in training (exp51e, Jonathan 2026-12-09): the model built for training uses
    the centred map in its heatmap, presence and policy input (step 0 heatmap = w_h * centred c, picture rows only),
    and a short run trains with finite losses."""
    from canvit.search.model import centre_cosine_inputs
    cfg = _cfg(visual_share=0.5, cosine_map=True, cosine_init=(7.0, 3.0, -1.0, 5.0, 2.0, -0.5),
               scene_optim_group="backbone", eval_cosine_baseline=True, cosine_centre="visual")
    task = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    model, _ = task.build_model(torch.device("cpu"))
    assert model.cosine_centre == "visual"
    b = _batch(6, seed=3)
    cue = resolve_cue(model, task._cue_of(b, torch.device("cpu"), model))
    assert cue.visual.any() and (~cue.visual).any()
    x = torch.randn(6, G, G, model.canvit.canvas_dim)
    heat, pres = model.search_head(x, cue)
    scene = model.scene["std"].destandardize(model.predict_scene(x).float())
    s, r = centre_cosine_inputs(scene, cue.raw.float(), cue.visual, "visual", model.scene["std"].mean)
    c = torch.nn.functional.cosine_similarity(s, r[:, None], dim=-1).view(6, G, G)
    plain = torch.nn.functional.cosine_similarity(scene, cue.raw[:, None].float(), dim=-1).view(6, G, G)
    v = cue.visual
    assert torch.equal(c[~v], plain[~v]) and not torch.allclose(c[v], plain[v])
    wh = torch.where(v, torch.tensor(5.0), torch.tensor(7.0))
    assert torch.allclose(heat, wh[:, None, None] * c, atol=1e-6)
    task2 = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    last = _run(task2, n_steps=3)
    assert task2.built.cosine_centre == "visual"
    assert torch.isfinite(torch.tensor(last["total_loss"]))



@pytest.mark.parametrize("readout", ["top_cos", "top_nocos"])
def test_presence_readout_top_cell(readout):
    """--cfg.presence-readout top_cos / top_nocos (row 27 exp52c): the presence Linear reads the head's last feature
    map at the argmax cell of the FINAL heatmap (head + w_h * c), per trial; top_cos adds w_p * c at that same cell +
    b_p, top_nocos nothing; the heatmap is unchanged; no presence gradient reaches the heatmap's output conv or w_h;
    trains with finite losses."""
    cfg = _cfg(visual_share=0.5, cosine_map=True, cosine_init=(7.0, 3.0, -1.0, 5.0, 2.0, -0.5))
    task = _TinyPromptTask(replace(cfg, presence_readout=readout), rl=_rl(reward="fractional"))
    model, _ = task.build_model(torch.device("cpu"))
    ref, _ = _TinyPromptTask(cfg, rl=_rl(reward="fractional")).build_model(torch.device("cpu"))
    assert model.head_kw["presence_readout"] == readout and "presence_readout" not in ref.head_kw
    torch.manual_seed(1)
    for p_ in (model.head.out.weight, model.head.out.bias, model.head.presence.weight, model.head.presence.bias):
        p_.data.normal_()  # zero at init: make both learned parts non-trivial
    ref.load_state_dict(model.state_dict())
    feats = {}
    model.head.post.register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))
    b = _batch(6, seed=3)
    cue = resolve_cue(model, task._cue_of(b, torch.device("cpu"), model))
    x = torch.randn(6, G, G, model.canvit.canvas_dim)
    heat, pres = model.search_head(x, cue)
    heat_ref, pres_ref = ref.search_head(x, cue)
    assert torch.equal(heat, heat_ref)  # the heatmap does not change
    c = model.cosine_map(x, cue)
    w = model.cos_w[cue.visual.long()]
    want = []
    for i in range(6):  # the formula, one trial at a time
        r, k = divmod(int(heat[i].argmax()), G)
        assert heat[i, r, k] == heat[i].max()
        p_i = model.head.presence(feats["h"][i, :, r, k])[0]
        if readout == "top_cos":
            p_i = p_i + w[i, 1] * c[i, r, k] + w[i, 2]
        want.append(p_i)
    assert torch.allclose(pres, torch.stack(want), atol=1e-5)
    assert not torch.allclose(pres, pres_ref, atol=1e-3)  # differs from the mean readout
    pres.sum().backward()
    assert model.head.out.weight.grad is None or not model.head.out.weight.grad.any()  # no gradient via the choice
    assert model.head.presence.weight.grad.ne(0).any()
    g = model.cos_w.grad
    if readout == "top_cos":
        assert g[:, 0].eq(0).all() and g[:, 1:].ne(0).any()
    else:
        assert g is None or not g.any()
    rl = _rl(reward="fractional", reward_center="running_mean", reward_scale="running_std", presence_reward="add",
             presence_reward_form="logit")  # the exp52c *-presrew arms
    last = _run(_TinyPromptTask(replace(cfg, presence_readout=readout), rl=rl), n_steps=3)
    assert torch.isfinite(torch.tensor(last["total_loss"]))


def test_presence_readout_refusals():
    from canvit.search.head import SearchHead
    with pytest.raises(ValueError, match="presence readout"):
        SearchHead(canvas_dim=8, n_classes=2, presence=True, presence_readout="max")
    task = _TinyPromptTask(replace(_cfg(), head="xattn", presence_readout="top_nocos"), rl=_rl(reward="fractional"))
    with pytest.raises(ValueError, match="FiLM head"):
        task.build_model(torch.device("cpu"))
    task = _TinyPromptTask(replace(_cfg(), presence_readout="top_cos"), rl=_rl(reward="fractional"))
    with pytest.raises(ValueError, match="cosine-map"):
        task.build_model(torch.device("cpu"))


def test_val_and_train_log_what_the_model_has(monkeypatch, tmp_path):
    """Audit 2026-12-11: a cosine-map run without --cfg.prompt.eval-cosine-baseline and without distillation still
    logs the cosine keys (L3), the presence head's AUC (L1), scene_cos (L2: it keeps the scene head) and learned w_pi
    (L5) to the tracker; training logs the unweighted loss terms per branch (L4)."""
    import canvit.core.teacher as teacher_mod
    monkeypatch.setattr(teacher_mod, "load_teacher", lambda *a, **k: _FakeTeacher())
    cfg = _cfg(visual_share=0.5, cosine_map=True, policy_residual=(4.0, 2.0), policy_residual_learn=True)
    assert not cfg.prompt.eval_cosine_baseline and cfg.prompt.distill_weight == 0
    task = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    model, head = task.build_model(torch.device("cpu"))
    joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))
    out = task.evaluate(model=model, head=head, val_loader=task.build_val_loader(), device=torch.device("cpu"),
                        step=0, joint=joint, run_dir=tmp_path)
    for ty in ("text", "visual"):
        for k in ("found_cos_t2_policy", "presence_auc_cos_t2_policy", "presence_auc_t2_policy",
                  "scene_cos_t2_policy"):
            assert f"{ty}/{k}" in out, k
    assert any(k.endswith("w_pi_text") for k in out) and any(k.endswith("w_pi_visual") for k in out)
    last = _run(_TinyPromptTask(cfg, rl=_rl(reward="fractional")), n_steps=2)
    assert {"full/heatmap_loss", "full/presence_loss"} <= set(last)
    assert all(torch.isfinite(torch.as_tensor(last[k])) for k in ("full/heatmap_loss", "full/presence_loss"))


def test_the_checkpoint_records_the_centring_and_a_mismatch_warns(monkeypatch, caplog):
    """Audit D11: a cosine-map model's model_config records cosine_centre; loading it under another centring warns
    (eval with another centring is legitimate, e.g. centred eval of a plain-trained run, so no refusal)."""
    from canvit.search import model as model_mod
    monkeypatch.setattr(model_mod, "load_pretraining", lambda repo: _pretraining_source())
    cfg = replace(_cfg(visual_share=0.5, cosine_map=True), scene_size=G * 16)
    task = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    model = SearchRunTask._build_prompt_model(task, torch.device("cpu"), None)
    mc = task.model_config(model)
    assert mc["prompt_kw"]["cosine_centre"] == "visual"
    with caplog.at_level("WARNING", logger="canvit.search.task"):
        SearchRunTask._build_prompt_model(task, torch.device("cpu"), mc)
        assert "cosine-centre" not in caplog.text
        mc["prompt_kw"]["cosine_centre"] = "none"
        SearchRunTask._build_prompt_model(task, torch.device("cpu"), mc)
        assert "trained with --cfg.prompt.cosine-centre none" in caplog.text


def test_row35_best_metric_and_select_metrics(tmp_path):
    """Row 35: best.pt by found_cell at the last glimpse (old: the mean over t1..), and the zero-shot checkpoints
    select*.pt by the selection-set found_cell at the last glimpse (mean and per type), each storing that step's
    selection-set thresholds; every named key is one the evaluation returns."""
    task = _TinyPromptTask(replace(_cfg(visual_share=0.5), eval_policies=("policy",)), rl=_rl(reward="fractional"))
    model, head = task.build_model(torch.device("cpu"))
    joint = task.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))
    assert task.best_metric == "found_cell_t2_policy"
    sel = task.select_metrics
    assert {k: v[0] for k, v in sel.items()} == {"select": "cs18sel/found_cell_t2_policy",
                                                  "select_text": "cs18sel/text/found_cell_t2_policy",
                                                  "select_visual": "cs18sel/visual/found_cell_t2_policy"}
    assert sel["select_text"][1] == ("cs18sel/text/presence_thr_t2_policy", "cs18sel/text/presence_thr_cos_t2_policy")
    out = task.evaluate(model=model, head=head, val_loader=task.build_val_loader(), device=torch.device("cpu"),
                        step=0, joint=joint, run_dir=tmp_path)
    assert task.best_metric in out and all(m in out for m, _ in sel.values())
    assert all(k in out for k in sel["select"][1] if "_cos" not in k)  # no cosine score in this config
    assert out["cs18sel/found_cell_t2_policy"] == pytest.approx((out["cs18sel/text/found_cell_t2_policy"]
                                                                 + out["cs18sel/visual/found_cell_t2_policy"]) / 2)
    # old criterion, a single prompt type, the valid part, no policy
    old = _TinyPromptTask(replace(task.cfg, best_criterion="found_cell_mean"), rl=_rl())
    old._joint = task._joint
    assert old.best_metric == "found_cell_mean_policy"
    one = _TinyPromptTask(replace(task.cfg, prompt=replace(task.cfg.prompt, visual_share=0.0,
                                                           best_prompt_type="text")), rl=_rl())
    one._joint = task._joint
    assert list(one.select_metrics) == ["select"] and one.best_metric == "text/found_cell_t2_policy"
    valid = _TinyPromptTask(replace(task.cfg, cs18_val_part="valid"), rl=_rl())
    valid._joint = task._joint
    assert valid.select_metrics == {}
    assert _TinyPromptTask(task.cfg, rl=_rl()).select_metrics == {}  # no learned policy: no COCO-Search18 pass

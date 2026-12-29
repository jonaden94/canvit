"""The ``gaze`` task: replay human scanpaths through CanViT and train its policy to predict the next fixation.

The harness drives it like any frozen-probe task: the selector puts glimpse t where the replay says (the person's
fixation t), ``forward_glimpse`` updates the canvas, and the task loss after it is the cross-entropy of fixation t + 1.
Validation and scoring run the same per-glimpse code (:func:`replay`)."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader

from canvit.core import Viewpoint
from canvit.core.patcher.foveated import fix_backbone_retina
from canvit.core.policy.features import StateEncoder, _lnc
from canvit.gaze.config import GazeConfig
from canvit.gaze.data import GRID, EpochOrder, GazeDataset, GazeSet, Mirrored, collate
from canvit.gaze.model import CanViTForGaze
from canvit.harness.rollout import GlimpseOut, TaskLoss
from canvit.harness.rollout.episode import consumes_full_image
from canvit.harness.rollout.selector import RandomSelector
from canvit.harness.rollout.viewpoint import Viewpoint as NamedViewpoint
from canvit.harness.rollout.viewpoint import ViewpointType
from canvit.scanpath.data import clamp_to_content
from canvit.scanpath.models import _pixel_cells

log = logging.getLogger(__name__)
LN2 = float(np.log(2))


class ReplaySelector(RandomSelector):
    """Glimpse t lands at ``places[:, t]`` (set per batch by ``GazeRunTask.bind``), at the configured view scale."""

    places: Tensor

    def select(self, *, vp_type, ctx, t, batch_size, device, state) -> NamedViewpoint:
        scales, _ = self.view_scales(rollout_scales=ctx.rollout_scales, batch_size=batch_size, device=device)
        return NamedViewpoint(name="replay", centers=self.places[:, t].flip(-1), scales=scales)  # (y, x)


class BoundGazeTask:
    """One batch. ``forward_glimpse`` is called once per fixation, in order; its readout is the policy's scores [B, G*G]
    for the next fixation."""

    def __init__(self, task: GazeRunTask, model: CanViTForGaze, batch: dict[str, Tensor]):
        self.task, self.batch, self.t = task, batch, 0
        self.glimpses, self.features = task.cfg.glimpses, task.cfg.features
        self.fix, self.cell = batch["fix"], batch["cell"]
        self.log_count, self.log_bias = task.cell_tables(batch)
        self.log_prior = torch.where(self.log_count.isfinite(), self.log_bias - self.log_count, 0.0)
        self.rollout_length = self.fix.shape[1] - 1
        self.n_targets = int((batch["n_fix"] - 1).sum())
        self._feats: Tensor | None = None

    def forward_glimpse(self, *, model: Any, images: Tensor, state, viewpoint: Viewpoint, backbone_no_grad: bool):
        model = getattr(model, "module", model)
        t, self.t = self.t, self.t + 1
        new = self._feats is None or (self.features == "canvas" and self.glimpses in ("own", "other_picture"))
        if new:
            with torch.no_grad() if backbone_no_grad else nullcontext():
                if self.features == "dinov3":
                    self._feats = self.task.sharp_features(images)
                else:
                    if self.glimpses != "none":
                        state = model.canvit(image=images, state=state, viewpoint=viewpoint).state
                    with torch.autocast(images.device.type, enabled=False):
                        self._feats = self.task.encoder(model)(state)
        with torch.autocast(images.device.type, enabled=False):  # fp32 as every policy scorer in the harness
            scores = model.head(self._feats.float(), self.fix[:, :t + 1], self.log_prior)
        return GlimpseOut(readout=(t, scores), state=state, vpe=None)

    def log_map(self, readout) -> Tensor:
        """[B, G*G] predicted log probability of each cell for fixation t + 1 (-inf: no picture pixel in the cell)."""
        _, scores = readout
        return torch.log_softmax(scores.float() + self.log_count, -1)

    def log_probs(self, readout) -> tuple[Tensor, Tensor, Tensor]:
        """Of fixation t + 1: log p(cell), log p(cell) of the centre bias, and which rows have such a fixation."""
        t, _ = readout
        rows = self.batch["n_fix"] > t + 1
        cell = self.cell[:, t + 1].clamp(min=0)[:, None]
        logp = self.log_map(readout).gather(1, cell)[:, 0]
        return logp, self.log_bias.gather(1, cell)[:, 0], rows

    def side_mass(self, readout) -> tuple[Tensor, Tensor]:
        """Of fixation t + 1: the predicted probability of a cell strictly left / right of fixation t's cell column."""
        t, scores = readout
        p = torch.softmax(scores.float() + self.log_count, -1).view(-1, GRID, GRID).sum(1)  # [B, columns]
        col = (self.cell[:, t].clamp(min=0) % GRID)[:, None]
        c = torch.arange(GRID, device=p.device)[None]
        return (p * (c < col)).sum(1), (p * (c > col)).sum(1)

    def step_loss(self, readout) -> TaskLoss:
        """Scaled so that the rollout's mean over glimpses is the mean over the batch's fixations (nats)."""
        logp, bias, rows = self.log_probs(readout)
        k = self.rollout_length / self.n_targets
        self._ig = ((logp - bias)[rows].sum() * k / LN2).detach()
        return TaskLoss(combined=-logp[rows].sum() * k)

    def glimpse_metrics(self, loss) -> dict[str, Tensor]:
        return {"ig_bits": self._ig}

    def per_image_loss(self, readout) -> Tensor:
        raise NotImplementedError("gaze trains no RL policy")


def use_retina(model: Any, retina: str | None, source: Any) -> None:
    """``--cfg.retina``: one named retina of a multi-retina backbone (``fix_backbone_retina``), or ``mixed``: none is
    fixed, so training draws one per scanpath and holds it for all its glimpses (the rollout engine, as in exp38's
    pretraining) and ``evaluate`` scores every retina on its own."""
    if retina != "mixed":
        fix_backbone_retina(model, retina, source)
        return
    if getattr(model.canvit.patcher, "n_retinas", 1) < 2:
        raise ValueError(f"--cfg.retina mixed needs a multi-retina backbone; {source} has one retina.")
    log.info("multi-retina backbone: no fixed retina (one drawn per scanpath in training; each scored in evaluate)")


def mixed_retinas(model: Any) -> bool:
    """A multi-retina backbone used with ``--cfg.retina mixed`` (no retina fixed)."""
    patcher = getattr(model, "module", model).canvit.patcher
    return getattr(patcher, "n_retinas", 1) > 1 and patcher.fixed_retina is None


@torch.no_grad()
def replay(task: GazeRunTask, model: CanViTForGaze, batch: dict[str, Tensor], amp: Any) -> tuple[BoundGazeTask, list]:
    """The training rollout without gradients: ``(bound task, [readout of glimpse 0, 1, ...])``."""
    bound = BoundGazeTask(task, model, batch)
    sel = task.selector_for(batch)
    B, dev = batch["image"].shape[0], batch["image"].device
    state = model.init_state(batch_size=B, canvas_grid_size=GRID)
    ctx = sel.start_rollout(t0_type=ViewpointType.FULL, batch_size=B, device=dev)
    out = []
    for t in range(bound.rollout_length):
        vp = sel.select(vp_type=ViewpointType.RANDOM, ctx=ctx, t=t, batch_size=B, device=dev, state=state)
        with amp:
            g = bound.forward_glimpse(model=model, images=batch["image"], state=state, backbone_no_grad=True,
                                      viewpoint=Viewpoint(centers=vp.centers, scales=vp.scales))
        state = g.state
        out.append(g.readout)
    return bound, out


class GazeRunTask:
    name = "gaze"
    display_frame = "scene"
    best_metric = "ig"

    def __init__(self, cfg: GazeConfig):
        self.cfg = cfg
        self._sets: list[GazeSet] | None = None
        self._encoder = self._teacher = None
        self._start_step = 0  # > 0: a resumed run (resume_start_step, called before the loaders are built)
        self._tables: dict[tuple[int, int, int], tuple[Tensor, Tensor]] = {}

    # --- data
    @property
    def sets(self) -> list[GazeSet]:
        if self._sets is None:
            c = self.cfg
            self._sets = [GazeSet(c.pool, n) for n in c.sets]
            self.bias = []
            for s in self._sets:
                # always of ALL training pictures: the same zero point for every training fraction
                b = s.centre_bias(c.max_fixations)
                log.info("%s: centre bias bandwidth %.3f, uniform %.3f, %.3f bits over uniform (cross-validated)",
                         s.name, b.bandwidth, b.eps, b.cv_bits)
                self.bias.append(b)
        return self._sets

    def cell_tables(self, batch) -> tuple[Tensor, Tensor]:
        """[B, G*G] log pixels per cell and log centre-bias probability per cell (-inf: no picture there)."""
        rows = []
        for s, (h, w), p in zip(batch["set"].tolist(), batch["hw"].tolist(), batch["picture"].tolist()):
            per_picture = getattr(self.bias[s], "per_picture", False)  # a test-only set: leave this picture out
            key = (s, h, w, p) if per_picture else (s, h, w)
            if key not in self._tables:
                with np.errstate(divide="ignore"):
                    n = np.log(_pixel_cells(h, w, self.cfg.scene_size, GRID)[1])
                args = (h, w, self.cfg.scene_size, GRID) + ((p,) if per_picture else ())
                b = self.bias[s].cell_log_prob(*args)
                self._tables[key] = tuple(torch.tensor(v, dtype=torch.float32, device=batch["hw"].device) for v in (n, b))
            rows.append(self._tables[key])
        n, b = torch.stack([r[0] for r in rows]), torch.stack([r[1] for r in rows])
        if "mirror" in batch and bool(batch["mirror"].any()):  # a mirrored sample has the mirrored tables
            m = batch["mirror"].to(n.device)[:, None]
            flip = lambda x: x.view(-1, GRID, GRID).flip(-1).reshape(len(x), -1)  # noqa: E731
            n, b = torch.where(m, flip(n), n), torch.where(m, flip(b), b)
        return n, b

    def dataset(self, k: int, split: str, fraction: float = 1.0) -> GazeDataset:
        c, s = self.cfg, self.sets[k]
        return GazeDataset(s, s.indices(split, fraction), set_id=k, scene_size=c.scene_size,
                           max_fixations=c.max_fixations, start=c.start, glimpses=c.glimpses)

    def build_loaders(self, *, world_size: int, rank: int):
        if world_size > 1:
            raise RuntimeError("gaze does not support DDP: its loader does not shard by rank")
        c = self.cfg
        train = ConcatDataset([self.dataset(k, sp, c.train_fraction) for k in range(len(self.sets))
                               for sp in c.train_splits])
        log.info("training scanpaths: %s", [len(d) for d in train.datasets])
        order = EpochOrder(len(train), batch_size=c.batch_size, seed=c.seed, start_step=self._start_step, mirror=c.mirror)
        if c.mirror:
            train = Mirrored(train)
        loader = DataLoader(train, batch_size=c.batch_size, sampler=order, drop_last=True, num_workers=c.num_workers,
                            collate_fn=collate, pin_memory=True, persistent_workers=c.num_workers > 0,
                            generator=torch.Generator().manual_seed(c.seed))
        return loader, self.build_val_loader()

    def build_val_loader(self) -> DataLoader:
        c = self.cfg
        val = ConcatDataset([self.dataset(k, c.eval_split) for k in range(len(self.sets))])
        order = np.argsort(np.concatenate([d.data.length[d.indices].clip(max=c.max_fixations) for d in val.datasets]),
                           kind="stable").tolist()  # batches of equal length
        return DataLoader(val, batch_size=c.eval_batch_size, sampler=order, num_workers=c.num_workers,
                          collate_fn=collate, pin_memory=True)

    # --- model
    def head_kw(self) -> dict:
        c = self.cfg
        kw = {"history": c.history, "width": c.width, "block_layers": c.block_layers, "levels": c.levels}
        if c.history_last_only:  # only when set, so earlier checkpoints' head_kw stay as they were
            kw["history_last_only"] = True
        if c.film_cond_dim is not None:
            kw["film_cond_dim"] = c.film_cond_dim
        if not c.centre_bias_term:
            kw["centre_bias"] = False
        return kw

    def build_model(self, device, prior_model_config=None):
        c = self.cfg
        if prior_model_config:
            mc = prior_model_config
            model = CanViTForGaze(backbone_name=mc["backbone_name"], model_config=mc["canvit"],
                                  glimpse_grid_size=mc["glimpse_grid_size"], head_kw=mc["head_kw"])
        else:
            if c.model_repo is None:
                raise ValueError("--cfg.model-repo is required: the pretrained foveated CanViT (.pt)")
            head_kw = self.head_kw()
            if c.features == "dinov3":
                head_kw["feature_dim"] = self.teacher(device).embed_dim
            model = CanViTForGaze.from_pretrained_backbone(c.model_repo, head_kw=head_kw)
            if c.init_policy is not None:
                from canvit.harness.infra.checkpoint import policy_state_of
                state = policy_state_of(torch.load(c.init_policy, map_location="cpu", weights_only=False),
                                        path=c.init_policy)
                if state is None:
                    raise ValueError(f"{c.init_policy} holds no learned policy")
                if c.init_policy_full:
                    if c.init_policy_scale != 1.0:
                        raise ValueError("init_policy_full takes the policy's output layer as it is: no init_policy_scale")
                    model.head.load_policy_full(state["scorer"])
                else:
                    model.head.load_policy(state["scorer"], c.init_policy_scale)
                log.info("policy started from %s%s", c.init_policy, " (every scorer weight)" if c.init_policy_full else "")
        if not consumes_full_image(model):
            raise ValueError("the gaze task needs a foveated backbone (it fixates; it does not zoom)")
        use_retina(model, c.retina, c.model_repo)
        model.to(device)
        return model, model.head

    def teacher(self, device):
        if self._teacher is None:
            from canvit.core.teacher import DINOV3_VITB16_REPO, load_teacher
            self._teacher = load_teacher(DINOV3_VITB16_REPO, device)
        return self._teacher

    def sharp_features(self, images: Tensor) -> Tensor:
        x = self.teacher(images.device).forward_norm_features(images).patches.float()
        return _lnc(x.transpose(1, 2).reshape(len(x), -1, GRID, GRID))

    def encoder(self, model) -> StateEncoder:
        """Canvas -> scorer features, the encoder every policy in the harness uses."""
        if self._encoder is None or self._encoder.seg is not model:
            self._encoder = StateEncoder(model, canvas_grid=GRID, feature_groups=("ln_feat",))
        self._encoder.reset()
        return self._encoder

    def canvas_grid(self, model) -> int:
        return GRID

    def is_foveated(self, model) -> bool:
        return True

    def branches(self):
        return [ViewpointType.RANDOM]

    def build_selector(self, *, device, canvas_grid, is_foveated):
        fs = self.cfg.foveated_scale
        self._selector = ReplaySelector(is_foveated=True, foveated_scale=fs, min_viewpoint_scale=1.0)
        return self._selector

    def selector_for(self, batch) -> ReplaySelector:
        sel = ReplaySelector(is_foveated=True, foveated_scale=self.cfg.foveated_scale, min_viewpoint_scale=1.0)
        sel.places = self._places(batch)
        return sel

    @staticmethod
    def _places(batch) -> Tensor:
        p = batch["places"]
        return torch.stack([clamp_to_content(p[:, t], batch["content"]) for t in range(p.shape[1])], 1)

    # --- training
    def caps(self):
        from canvit.harness.spec import TaskCaps
        return TaskCaps(has_head=True, supports_policy=False, supports_ddp=False)

    def default_spec(self):
        from canvit.harness.spec import BpttSpec, GroupOptim, ScheduleSpec, TrainSpec, fixed_horizon_bptt
        c = self.cfg
        sched = ScheduleSpec(kind="warmup_cosine", warmup_steps=c.warmup_steps, total_steps=c.max_steps)
        optim = {"head": GroupOptim(lr=c.peak_lr, weight_decay=c.weight_decay, schedule=sched)}
        if c.backbone_lr <= 0:
            # backward after every glimpse: the same gradients as 'none' (nothing links the glimpses), but one
            # policy graph in memory instead of nine (> 21 GB at batch 20)
            return TrainSpec.probe(bptt=BpttSpec(mode="chunked", chunk_size=1, horizon=c.n_timesteps), optim=optim)
        optim["backbone"] = GroupOptim(lr=c.backbone_lr, weight_decay=c.weight_decay, schedule=sched)
        return TrainSpec.finetune(
            bptt=fixed_horizon_bptt(frozen=False, horizon=c.n_timesteps, chunk_size=c.bptt_chunk_size), optim=optim)

    def build_policy(self, *a, **kw):
        raise NotImplementedError("the gaze policy is the task's head; --preset policy_only / joint do not apply")

    def trainable_param_groups(self, *, model, head, joint, spec):
        groups = {}
        if spec.train_backbone:
            groups["backbone"] = list(model.canvit.parameters())
        if spec.train_head:
            groups["head"] = list(model.head.parameters())
        return groups

    def resume_start_step(self, payload, scheduler):
        self._start_step = scheduler.last_epoch
        return self._start_step

    def resume_state(self):
        return {}

    def _to_device(self, batch, device):
        return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

    def batch_images(self, batch, device):
        self._batch = self._to_device(batch, device)
        return self._batch["image"]

    def bind(self, batch, device, *, model, head):
        self._selector.places = self._places(self._batch)
        return BoundGazeTask(self, getattr(model, "module", model), self._batch)

    # --- evaluation
    @torch.no_grad()
    def evaluate(self, *, model, head, val_loader, device, step, tracker=None, run_dir=None, joint=None) -> dict:
        """As ``_evaluate_one``. With ``--cfg.retina mixed``: every retina scored on its own; ``ig_<retina>`` and the
        other keys per retina (``<key>_<retina>``), ``ig`` = the mean over retinas (it chooses the best checkpoint).
        To save scores, evaluate one retina (``--cfg.retina <name>``)."""
        if not mixed_retinas(model):
            return self._evaluate_one(model=model, head=head, val_loader=val_loader, device=device, step=step)
        if self.cfg.save_scores is not None:
            raise ValueError("--cfg.retina mixed scores every retina; to save scores choose one with --cfg.retina")
        patcher = getattr(model, "module", model).canvit.patcher
        out: dict[str, float] = {}
        try:
            for i, name in enumerate(patcher.retina_names):
                patcher.set_retinas(i)
                one = self._evaluate_one(model=model, head=head, val_loader=val_loader, device=device, step=step)
                out |= {f"{k}_{name}": v for k, v in one.items()}
        finally:
            patcher.set_retinas(None)
        out["ig"] = float(np.mean([out[f"ig_{name}"] for name in patcher.retina_names]))
        out["prior_weight"] = float(getattr(model, "module", model).head.prior_weight)
        return out

    def _evaluate_one(self, *, model, head, val_loader, device, step) -> dict:
        """Information gain over the centre bias (bits per fixation, on the scene grid): per set ``ig_<set>`` (mean over
        pictures) and per fixation index; ``ig`` = the mean of the sets. ``cfg.save_scores``: every scored fixation
        (set, picture, subject, scanpath, t, log p and the centre bias's log p of its cell, nats)."""
        model = getattr(model, "module", model)
        was = model.head.training
        model.head.eval()
        amp: Any = nullcontext()
        if device.type == "cuda" and self.cfg.amp:
            bf16 = torch.cuda.get_device_capability(device) >= (8, 0)
            amp = torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16)
        keys = ("set", "picture", "subject", "scanpath", "t", "logp", "bias", "p_left", "p_right", "col_from", "col_to")
        maps = self.cfg.save_scores is not None and self.cfg.save_maps
        rows: dict[str, list[np.ndarray]] = {k: [] for k in keys + (("map",) if maps else ())}
        for batch in val_loader:
            batch = self._to_device(batch, device)
            bound, readouts = replay(self, model, batch, amp)
            for r in readouts:
                logp, bias, ok = bound.log_probs(r)
                for k in ("set", "picture", "subject", "scanpath"):
                    rows[k].append(batch[k][ok].cpu().numpy())
                rows["t"].append(np.full(int(ok.sum()), r[0] + 1))
                rows["logp"].append(logp[ok].cpu().numpy())
                rows["bias"].append(bias[ok].cpu().numpy())
                left, right = bound.side_mass(r)
                rows["p_left"].append(left[ok].cpu().numpy())
                rows["p_right"].append(right[ok].cpu().numpy())
                for k, dt in (("col_from", 0), ("col_to", 1)):  # the person's cell columns of fixations t and t + 1
                    rows[k].append((batch["cell"][:, r[0] + dt].clamp(min=0) % GRID)[ok].cpu().numpy())
                if maps:
                    rows["map"].append(bound.log_map(r)[ok].half().cpu().numpy())
        model.head.train(was)
        r = {k: np.concatenate(v) for k, v in rows.items()}
        if self.cfg.save_scores is not None:
            Path(self.cfg.save_scores).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.cfg.save_scores, set_names=np.array(self.cfg.sets), split=self.cfg.eval_split, **r)
        ig = (r["logp"] - r["bias"]) / LN2
        out: dict[str, float] = {}
        for k, name in enumerate(self.cfg.sets):
            s = r["set"] == k
            out[f"ig_{name}"] = picture_mean(ig[s], r["picture"][s])
            for t in np.unique(r["t"][s]):
                out[f"ig_{name}_t{t}"] = float(ig[s & (r["t"] == t)].mean())
        out["ig"] = float(np.mean([out[f"ig_{n}"] for n in self.cfg.sets]))
        out["prior_weight"] = float(model.head.prior_weight)
        return out

    def model_config(self, model):
        from dataclasses import asdict
        core = getattr(model, "module", model)
        return {"task": "gaze", "backbone_name": core.backbone_name, "canvit": asdict(core.canvit.cfg),
                "glimpse_grid_size": core.glimpse_grid_size, "head_kw": dict(core.head_kw),
                "model_repo": self.cfg.model_repo, "canvas_grid": GRID}

    def checkpoint_metadata(self, model):
        from canvit.checkpoint import downstream_pretrain_view_scale
        patcher = getattr(model.canvit.cfg, "patcher_name", None)
        return {"task": "gaze", "scene_size": self.cfg.scene_size, "n_timesteps": self.cfg.n_timesteps,
                "model_repo": str(self.cfg.model_repo),
                "pretrain_view_scale": downstream_pretrain_view_scale(
                    patcher_name=patcher, foveated_scale=self.cfg.foveated_scale)}


def picture_mean(values: np.ndarray, picture: np.ndarray) -> float:
    """Mean over pictures of the per-picture means."""
    _, inv = np.unique(picture, return_inverse=True)
    return float((np.bincount(inv, values) / np.bincount(inv)).mean())

"""Viewpoint-selection seam for the unified harness (unification master plan §4.2).

A Selector decides where the next glimpse goes, consulted inside the rollout.
P1 ships RandomSelector only — a byte-for-byte extraction of training_step's
historical closures (``_foveated_random_vp`` / ``make_named_vp`` and the
per-rollout scale draw): same RNG calls in the same order, so the parity probe
digest is unchanged. PolicySelector / MixtureSelector (ε-curriculum) arrive in
P3/P4 — the ``state`` and ``t`` arguments exist for them and are unused here.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor

from canvit.core import RecurrentState
from canvit.harness.config import FoveatedScaleConfig
from canvit.harness.rollout.viewpoint import Viewpoint as NamedViewpoint
from canvit.harness.rollout.viewpoint import ViewpointType, random_foveated_viewpoint, sample_view_scales


@dataclass
class RolloutCtx:
    """Per-rollout selector state (one branch = one rollout)."""

    rollout_scales: Tensor | None  # frozen [B] view scale for foveated mode='per_rollout'
    cond: Callable[[], Tensor] | None = None
    """Target conditioning for a FiLM-conditioned scorer (visual search): returns the
    policy's target embedding [B, cond_dim], recomputed on every call so no graph is
    reused across a backward. Set by the caller after ``start_rollout``; None (every
    existing task) leaves the scorer call exactly as it was."""
    task_map: Callable[[RecurrentState], Tensor] | None = None
    """The task's map for a scorer with the ``task_map`` group (``PolicySelector.task_map``): state -> [B, G, G]
    (visual search's cosine map). Set by the caller after ``start_rollout``, like ``cond``."""


class Selector(Protocol):
    def start_rollout(
        self, *, t0_type: ViewpointType, batch_size: int, device: torch.device
    ) -> RolloutCtx: ...

    def select(
        self,
        *,
        vp_type: ViewpointType,
        ctx: RolloutCtx,
        t: int,
        batch_size: int,
        device: torch.device,
        state: RecurrentState,
    ) -> NamedViewpoint: ...


@dataclass
class PolicySelector:
    """Policy-driven selection through the P1 seam (P4a): featurize the live state
    with a core StateEncoder, score all candidates with a ViewpointScorer, pick by
    argmax (deploy semantics) or softmax sampling (on-policy PG). FULL viewpoints
    (the t0 anchor) delegate to a RandomSelector so patcher-specific FULL handling
    (foveated fixed-scale) stays in one place.

    The caller controls grad/eval context (run inside torch.no_grad() + net.eval()
    for pure deployment; leave grad on train-mode net for in-graph training). After
    each select() the aux needed for a training loss is stashed on `last_aux`
    (feats, flat_idx, scores) — the joint trainer (P4b) reads it; deployment-only
    callers ignore it."""

    net: object  # ViewpointScorer (duck-typed: feats -> [B, n_scale, cpa, cpa])
    encoder: object  # StateEncoder (duck-typed: state -> feats); reset() per rollout
    vp_flat: Tensor  # [A, 3] (cy, cx, scale) candidate table
    fallback: "RandomSelector"  # FULL handling + rollout_scales draw
    mode: str = "argmax"  # "argmax" (deploy/ε-greedy base) | "sample" (PG on-policy)
    prime_on_policy: float = 1.0
    """argmax mode only: fraction of picks taken by the net's argmax; the rest are a
    uniformly random CANDIDATE (ε-greedy DAgger). 1.0 (default) = pure argmax =
    deploy, and consumes NO RNG (P4a parity). <1.0 draws the ε-greedy mask/index."""
    feats_detached: bool = False
    """Detach the state before featurizing, so the policy gradient reaches only the
    scorer (not the backbone). Default False keeps P4a's no_grad-context behavior."""
    select_bn_eval: bool = False
    """Choose the glimpse with a SEPARATE eval-mode ``no_grad`` forward instead of reusing
    the grad-carrying train-mode scores ("BN mode (b)", `ade20k/rl_train.py`'s default).

    The scorer carries one BatchNorm (`frontend.bn`), so a train-mode selection normalizes
    on batch statistics where the RL reference uses running statistics — the two disagree on
    45.7% of chosen glimpses, and mode (a) measured 0.19 mIoU t4 worse at matched CE
    (exp27 arm A vs arm C). Costs one extra scorer forward per glimpse (~9% step time).

    **Default False on purpose:** with it off this method is byte-identical to its previous
    form, so the `run_rollout` parity digest is unaffected. Adds NO RNG draws either way."""
    generator: torch.Generator | None = None
    last_aux: dict | None = None
    efference_copy: bool = False
    """Append the efference copy (where the policy looks now: a Gaussian bump at the current fixation,
    ``core.policy.features.efference_copy_map``) as the scorer's LAST input channel. Off (default):
    byte-identical to before, no extra state."""
    task_map: bool = False
    """Append the task's map (``RolloutCtx.task_map``, detached: the policy gradient stays out of the model) as an
    input channel, before the efference copy (``core.policy.features.TASK_MAP``). Off (default): byte-identical."""
    task_map_residual: bool = False
    """Residual policy (visual search, exp51b): ADD ``w * task_map`` to the scorer's logits before softmax / argmax, with
    ``w`` [B] from the map callable's ``residual_weight()`` (``RolloutCtx.task_map`` must carry it). The loss and the
    entropy see the summed logits, so with a zero learned part the policy IS softmax(w * map). Needs ``task_map`` and
    the fixation action space (one score per map cell). Off (default): byte-identical."""
    efcopy_sigma: float | None = None
    """The bump's sigma in scene units ([-1, 1]); None = one policy-grid cell (2 / grid)."""
    history: bool = False
    """Append the gaze head's fixation history (``core.policy.features.history_maps`` of every glimpse centre of this
    rollout so far, t0's included) as the scorer's last ``HISTORY_CHANNELS`` channels (``JointPolicyConfig.history``).
    Off (default): byte-identical to before, no extra state."""
    kl_ref: object | None = None
    """A frozen reference scorer (search, ``--cfg.policy-kl-gaze``: the gaze head the policy started from). When set and
    gradients are on, every policy pick also scores the same input with it (``no_grad``, cue 0) into
    ``last_aux["ref_scores"]`` for the KL term of ``JointPolicy.glimpse_loss``. None (default): byte-identical."""
    _past: list = field(default_factory=list, init=False, repr=False)
    # every glimpse centre (cy, cx) of this rollout (history); init=False as _last_centres
    _last_centres: Tensor | None = field(default=None, init=False, repr=False)
    # the current fixation (efference_copy); init=False: a dataclasses.replace copy (deploy_selector)
    # starts empty, so nothing from training leaks into a deploy rollout

    def start_rollout(
        self, *, t0_type: ViewpointType, batch_size: int, device: torch.device
    ) -> RolloutCtx:
        if hasattr(self.encoder, "reset"):
            self.encoder.reset()  # type: ignore[attr-defined]
        self.last_aux = None
        self._last_centres = None
        self._past = []
        return self.fallback.start_rollout(t0_type=t0_type, batch_size=batch_size, device=device)

    def scorer_input(self, feats: Tensor, centres: Tensor | None, task_map: Tensor | None = None,
                     past: Tensor | None = None) -> Tensor:
        """The scorer's input for the state encoder's ``feats`` [B, C, G, G] when the policy looks at
        ``centres`` [B, 2] (cy, cx) now (None: the scene centre, before any glimpse): ``feats`` itself,
        or with the task's map ``task_map`` [B, G', G'] (``self.task_map``) and then the efference copy or the
        history appended (``history_input``: of ``past``, else of this rollout's glimpses so far).
        Every caller that runs the scorer itself (figures, teacher-forced evaluation) must go through this, so the
        input is the selector's own."""
        if self.task_map:
            if task_map is None:
                raise ValueError("this policy reads the task's map (task_map group): the caller must hand it "
                                 "(RolloutCtx.task_map)")
            m = task_map.detach().float().unsqueeze(1)
            if m.shape[-1] != feats.shape[-1]:
                m = F.adaptive_avg_pool2d(m, feats.shape[-1])
            feats = torch.cat([feats, m.to(feats.dtype)], dim=1)
        if self.history:
            return self.history_input(feats, past)
        if not self.efference_copy:
            return feats
        from canvit.core.policy.features import efference_copy_map
        grid = feats.shape[-1]
        if centres is None:
            centres = torch.zeros(feats.shape[0], 2, device=feats.device)
        sigma = self.efcopy_sigma if self.efcopy_sigma is not None else 2.0 / grid
        return torch.cat([feats, efference_copy_map(centres.to(feats.device), grid, sigma).to(feats.dtype)], dim=1)

    @staticmethod
    def map_residual(task_map: Tensor, weight: Tensor, n_actions: int) -> Tensor:
        """[B, n_actions] = ``weight`` [B] x ``task_map`` [B, G, G], pooled to the action grid (sqrt(n_actions) per
        axis) when G differs. The map is detached (the policy gradient stays out of the model); ``weight`` is not, so a
        learnable w_pi (``prompt.policy_residual_learn``) gets the policy loss's gradient."""
        g = int(round(n_actions ** 0.5))
        assert g * g == n_actions, f"residual policy needs a square fixation grid, got {n_actions} actions"
        m = task_map.detach().float()
        if m.shape[-1] != g:
            m = F.adaptive_avg_pool2d(m.unsqueeze(1), g).squeeze(1)
        return weight.float()[:, None] * m.reshape(m.shape[0], -1)

    def note_fixation(self, centres: Tensor) -> None:
        """The fixation actually taken, when the caller overrides this selector's pick (teacher-forced
        evaluation): the efference copy must show where the model looks, not what it proposed."""
        if self.efference_copy:
            self._last_centres = centres.detach()
        if self.history and self._past:
            self._past[-1] = centres.detach()

    def past_centres(self, batch_size: int, device: torch.device | str = "cpu") -> Tensor:
        """[B, t, 2] (cy, cx) of this rollout's glimpses so far (t0's included), the history's input."""
        return torch.stack(self._past, 1) if self._past else torch.zeros(batch_size, 0, 2, device=device)

    def history_input(self, feats: Tensor, past: Tensor | None = None) -> Tensor:
        """``feats`` [B, C, G, G] with the history maps appended: of ``past`` [B, t, 2] (cy, cx) when given (a caller
        that runs the scorer outside this selector's rollout, e.g. figures), else of this rollout's glimpses so far."""
        from canvit.core.policy.features import history_maps
        if past is None:
            past = self.past_centres(feats.shape[0], feats.device)
        maps = history_maps(past.to(feats.device).float().flip(-1), grid=feats.shape[-1])  # (cy, cx) -> (x, y)
        return torch.cat([feats, maps.to(feats.dtype)], dim=1)

    def select(
        self,
        *,
        vp_type: ViewpointType,
        ctx: RolloutCtx,
        t: int,
        batch_size: int,
        device: torch.device,
        state: RecurrentState,
    ) -> NamedViewpoint:
        if vp_type == ViewpointType.FULL:
            full = self.fallback.select(
                vp_type=vp_type, ctx=ctx, t=t, batch_size=batch_size, device=device, state=state
            )
            if self.efference_copy:
                self._last_centres = full.centers.detach()
            if self.history:
                self._past.append(full.centers.detach())
            return full
        if self.feats_detached:  # cut the backbone from the policy graph (scorer still learns)
            with torch.no_grad():
                feats = self.encoder(state)  # type: ignore[operator]
        else:
            feats = self.encoder(state)  # type: ignore[operator]
        tmap: Tensor | None = None
        if self.task_map:
            map_fn = getattr(ctx, "task_map", None)
            tmap = map_fn(state) if map_fn is not None else None
            feats = self.scorer_input(feats, self._last_centres, tmap)  # (+ the history, if any)
        elif self.efference_copy:
            feats = self.scorer_input(feats, self._last_centres)
        elif self.history:
            feats = self.history_input(feats)
        # `ctx` may be None on this path (callers that never start a rollout, e.g. the
        # select_bn_eval tests): the historical code never read it here, so neither may this.
        cond_fn = getattr(ctx, "cond", None)
        cond = cond_fn() if cond_fn is not None else None
        if cond is None:
            scores = self.net(feats.float()).reshape(batch_size, -1)  # type: ignore[operator]
        else:
            scores = self.net(feats.float(), cond=cond).reshape(batch_size, -1)  # type: ignore[operator]
        residual: Tensor | None = None
        if self.task_map_residual:
            weight_fn = getattr(getattr(ctx, "task_map", None), "residual_weight", None)
            if tmap is None or weight_fn is None:
                raise ValueError("task_map_residual: the caller must hand a task map with residual_weight() "
                                 "(RolloutCtx.task_map)")
            residual = self.map_residual(tmap, weight_fn(), scores.shape[1])
            scores = scores + residual
        if self.select_bn_eval:
            # Mode (b): SELECT under eval-mode BN (running stats), keeping `scores` — the
            # train-mode forward — for the loss. See the field docstring.
            was_training = self.net.training  # type: ignore[attr-defined]
            self.net.eval()  # type: ignore[attr-defined]
            with torch.no_grad():
                if cond is None:
                    sel_scores = self.net(feats.float()).reshape(batch_size, -1)  # type: ignore[operator]
                else:
                    sel_scores = self.net(feats.float(), cond=cond).reshape(batch_size, -1)  # type: ignore[operator]
            if was_training:
                self.net.train()  # type: ignore[attr-defined]
            if residual is not None:
                sel_scores = sel_scores + residual.detach()
        else:
            sel_scores = scores.detach()
        if self.mode == "sample":
            probs = torch.softmax(sel_scores.float(), dim=1)
            idx = torch.multinomial(probs, 1, generator=self.generator).squeeze(1)
        else:
            idx = sel_scores.argmax(dim=1)
            if self.prime_on_policy < 1.0:  # ε-greedy DAgger: mix in random candidates
                a = scores.shape[1]
                rand_idx = torch.randint(a, (batch_size,), device=device, generator=self.generator)
                on_pol = torch.rand(batch_size, device=device, generator=self.generator) < self.prime_on_policy
                idx = torch.where(on_pol, idx, rand_idx)
        self.last_aux = {"feats": feats, "flat_idx": idx, "scores": scores}
        if self.kl_ref is not None and torch.is_grad_enabled():
            with torch.no_grad():
                ref_cond = None if cond is None else torch.zeros_like(cond)
                ref = self.kl_ref(feats.float()) if ref_cond is None else self.kl_ref(feats.float(), cond=ref_cond)
            self.last_aux["ref_scores"] = ref.reshape(batch_size, -1)  # type: ignore[union-attr]
        acts = self.vp_flat[idx]
        if self.efference_copy:
            self._last_centres = acts[:, :2].detach()
        if self.history:
            self._past.append(acts[:, :2].detach())
        scales = acts[:, 2].contiguous()
        if self.fallback.is_foveated:
            # FIXATION action space: the candidate table's scale column is a hardcoded 1.0
            # (`fixation_candidates` has no scale dimension — the policy chooses WHERE to
            # look, never how wide). Taking that 1.0 literally pinned every policy glimpse
            # to full-field foveation regardless of `foveated_scale`, so on a model
            # pretrained at another scale (e.g. exp24's fixed_scale=2.0) the t0 anchor and
            # the random glimpses used 2.0 while the policy's used 1.0 — the out-of-
            # distribution view scale `Ade20kConfig.foveated_scale` warns actively degrades
            # the canvas. Ask the scale law instead, exactly as the random path does.
            #
            # No-op wherever it was already correct: `fixed` returns a constant and
            # `per_rollout` reads the frozen ctx scale, so NO RNG is consumed and
            # fixed_scale=1.0 (the default) reproduces the old value bit-for-bit. Only
            # `per_glimpse` draws, and only in the configuration that was broken.
            scales, _ = self.fallback.view_scales(
                rollout_scales=ctx.rollout_scales, batch_size=batch_size, device=device
            )
        return NamedViewpoint(
            name="policy", centers=acts[:, :2].contiguous(), scales=scales
        )


@dataclass
class MixtureSelector:
    """ε-mixture of random and policy selection — the warmup curriculum AND the
    DAgger prime_on_policy generalized (master plan §4.2): per SAMPLE, take the
    policy's pick with probability `p_policy`, else the random selector's. The
    trainer owns the schedule and just sets `p_policy` each step (0.0 -> pure
    random = today's behavior; 1.0 -> pure policy). FULL viewpoints always go to
    the random selector (t0 anchor). `last_mask` records which rows were
    policy-chosen (credit assignment in P4b)."""

    random_sel: "RandomSelector"
    policy_sel: PolicySelector
    p_policy: float = 0.0
    generator: torch.Generator | None = None
    last_mask: Tensor | None = None

    def start_rollout(
        self, *, t0_type: ViewpointType, batch_size: int, device: torch.device
    ) -> RolloutCtx:
        self.policy_sel.start_rollout(t0_type=t0_type, batch_size=batch_size, device=device)
        return self.random_sel.start_rollout(t0_type=t0_type, batch_size=batch_size, device=device)

    def select(
        self,
        *,
        vp_type: ViewpointType,
        ctx: RolloutCtx,
        t: int,
        batch_size: int,
        device: torch.device,
        state: RecurrentState,
    ) -> NamedViewpoint:
        if vp_type == ViewpointType.FULL or self.p_policy <= 0.0:
            self.last_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
            return self.random_sel.select(
                vp_type=vp_type, ctx=ctx, t=t, batch_size=batch_size, device=device, state=state
            )
        pol = self.policy_sel.select(
            vp_type=vp_type, ctx=ctx, t=t, batch_size=batch_size, device=device, state=state
        )
        if self.p_policy >= 1.0:
            self.last_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
            return pol
        rnd = self.random_sel.select(
            vp_type=vp_type, ctx=ctx, t=t, batch_size=batch_size, device=device, state=state
        )
        mask = torch.rand(batch_size, device=device, generator=self.generator) < self.p_policy
        self.last_mask = mask
        return NamedViewpoint(
            name="mixture",
            centers=torch.where(mask[:, None], pol.centers, rnd.centers),
            scales=torch.where(mask, pol.scales, rnd.scales),
        )


@dataclass
class RandomSelector:
    """The historical random viewing policy, patcher-aware and content-independent:
    uniform patcher -> safe-box-area sampler (p(s) ∝ (1-s), centers coupled to the
    safe box); foveated/square -> fixation-style viewpoints with the view scale
    drawn per FoveatedScaleConfig. This is the canonical random distribution the
    distribution tests pin (master plan §3)."""

    is_foveated: bool
    foveated_scale: FoveatedScaleConfig
    min_viewpoint_scale: float

    def start_rollout(
        self, *, t0_type: ViewpointType, batch_size: int, device: torch.device
    ) -> RolloutCtx:
        # Per-rollout scale: one scale per branch (per image), held across all of
        # this rollout's glimpses (per_rollout => constant scale within a rollout).
        # A FULL-start rollout is the scale-1 global anchor, so ALL its glimpses
        # (the full t0 AND its subsequent random glimpses) stay at scale=1 to keep
        # the rollout in-distribution; RANDOM-start rollouts use the sampled scale.
        rollout_scales: Tensor | None = None
        if self.is_foveated and self.foveated_scale.mode == "per_rollout":
            if t0_type == ViewpointType.FULL:
                rollout_scales = torch.ones(batch_size, device=device)
            else:
                rollout_scales = sample_view_scales(
                    batch_size, device,
                    distribution=self.foveated_scale.distribution,
                    min_scale=self.foveated_scale.min_scale,
                    max_scale=self.foveated_scale.max_scale,
                )
        return RolloutCtx(rollout_scales=rollout_scales)

    def view_scales(
        self, *, rollout_scales: Tensor | None, batch_size: int, device: torch.device
    ) -> tuple[Tensor, str]:
        """The foveated/square VIEW SCALE ``[B]`` for one glimpse, plus the matching
        ``center_mode`` — i.e. the ``foveated_scale`` law, on its own.

        Split out of ``_foveated_random_vp`` so the POLICY can share it: the foveation
        window is ``fix_size = scale * H``, and *what* scale to use is a property of how
        the backbone was pretrained, not of who picked the centre. ``PolicySelector``
        therefore takes its centre from the scorer and its scale from here, which is what
        ``fixation_candidates`` already documents ("the view scale comes from
        FoveatedScaleConfig at glimpse time, not from the policy").

        The extraction is behaviour-preserving for the random path: ``sample_view_scales``
        is still called at exactly the same point in the same branch, so the RNG stream —
        and therefore the pinned random-viewpoint distributions — is unchanged.
        """
        fs = self.foveated_scale
        if fs.mode == "fixed":
            return torch.full((batch_size,), float(fs.fixed_scale), device=device), "full_field"
        if fs.mode == "per_rollout":
            assert rollout_scales is not None
            scales = rollout_scales
        else:  # per_glimpse
            scales = sample_view_scales(
                batch_size, device, distribution=fs.distribution,
                min_scale=fs.min_scale, max_scale=fs.max_scale,
            )
        return scales, ("safebox" if fs.distribution == "safebox" else "full_field")

    def _foveated_random_vp(
        self, rollout_scales: Tensor | None, batch_size: int, device: torch.device
    ) -> NamedViewpoint:
        """RANDOM viewpoint for the foveated/square path, with the view scale
        drawn per ``foveated_scale`` (see :class:`FoveatedScaleConfig`).
        ``rollout_scales`` is the frozen [B] scale for ``mode='per_rollout'``."""
        scales, center_mode = self.view_scales(
            rollout_scales=rollout_scales, batch_size=batch_size, device=device
        )
        return random_foveated_viewpoint(batch_size, device, scales=scales, center_mode=center_mode)

    def select(
        self,
        *,
        vp_type: ViewpointType,
        ctx: RolloutCtx,
        t: int,
        batch_size: int,
        device: torch.device,
        state: RecurrentState,
    ) -> NamedViewpoint:
        """Create a NamedViewpoint (has .name for viz, convertible to canvit Viewpoint).

        Foveated/square path: RANDOM glimpses draw their view scale per
        ``foveated_scale`` (center per the chosen distribution). The FULL start
        glimpse is centered at fixation (center=0); its scale depends on mode:
        ``fixed`` -> the single training scale ``fixed_scale`` (so it matches every
        other glimpse; ``fixed_scale=1`` reproduces the original scale-1 full view),
        while ``per_rollout`` / ``per_glimpse`` keep it at scale=1 -- a full-image
        anchor that eases optimization (the RANDOM glimpses still zoom per the mode).
        Uniform path: existing safe-box-area sampler, FULL stays scale=1.
        """
        if vp_type == ViewpointType.RANDOM:
            if self.is_foveated:
                return self._foveated_random_vp(ctx.rollout_scales, batch_size, device)
            return NamedViewpoint.random(
                batch_size=batch_size, device=device, min_scale=self.min_viewpoint_scale
            )
        assert vp_type == ViewpointType.FULL
        if self.is_foveated and self.foveated_scale.mode == "fixed":
            return NamedViewpoint(
                name="full",
                centers=torch.zeros(batch_size, 2, device=device),
                scales=torch.full((batch_size,), float(self.foveated_scale.fixed_scale), device=device),
            )
        return NamedViewpoint.full_scene(batch_size=batch_size, device=device)


@dataclass
class TokenPolicySelector:
    """Selection from the model's own POLICY TOKENS (``CanViTConfig.n_policy_tokens > 0``;
    design note canvit_claude/canvit/active_pretraining/02-policy-tokens-design.md).

    The distribution comes from ``model.policy_log_probs(state)`` — the tokens and canvas
    after the previous glimpse — over the policy_grid^2 canvas cells, i.e. the candidate
    table ``fixation_candidates(policy_grid)``. Same interface as ``PolicySelector``
    (``mode``, ``prime_on_policy``, ``last_aux``), so ``JointPolicy``, ``deploy_selector`` and
    the PG loss work unchanged: ``last_aux["scores"]`` are log-probabilities, and
    ``log_softmax`` of a log-probability vector is the vector itself.
    No detaching: the tokens are processed by the backbone, so the policy gradient reaches it
    by construction (``build_policy`` requires ``feats_detached=False`` for this selector)."""

    model: object  # the core CanViT (has policy_log_probs)
    vp_flat: Tensor  # [A, 3] (cy, cx, 1.0), A = policy_grid^2
    fallback: "RandomSelector"
    mode: str = "sample"  # "sample" (PG on-policy) | "argmax" (deploy)
    prime_on_policy: float = 1.0  # argmax mode only; 1.0 = pure argmax, no RNG
    generator: torch.Generator | None = None
    last_aux: dict | None = None
    values: bool = False
    """True (QReg): the scores are the readout's unbounded per-cell values
    (``model.policy_values``) instead of log-probabilities."""

    def start_rollout(
        self, *, t0_type: ViewpointType, batch_size: int, device: torch.device
    ) -> RolloutCtx:
        self.last_aux = None
        return self.fallback.start_rollout(t0_type=t0_type, batch_size=batch_size, device=device)

    def select(
        self, *, vp_type: ViewpointType, ctx: RolloutCtx, t: int, batch_size: int,
        device: torch.device, state: RecurrentState,
    ) -> NamedViewpoint:
        if vp_type == ViewpointType.FULL:
            return self.fallback.select(
                vp_type=vp_type, ctx=ctx, t=t, batch_size=batch_size, device=device, state=state)
        logp = (self.model.policy_values(state) if self.values  # type: ignore[attr-defined]
                else self.model.policy_log_probs(state))  # type: ignore[attr-defined]  # [B, A] fp32
        if self.mode == "sample":
            idx = torch.multinomial(logp.detach().exp(), 1, generator=self.generator).squeeze(1)
        else:
            idx = logp.detach().argmax(dim=1)
            if self.prime_on_policy < 1.0:
                a = logp.shape[1]
                rand_idx = torch.randint(a, (batch_size,), device=device, generator=self.generator)
                on_pol = torch.rand(batch_size, device=device, generator=self.generator) < self.prime_on_policy
                idx = torch.where(on_pol, idx, rand_idx)
        self.last_aux = {"feats": None, "flat_idx": idx, "scores": logp}
        acts = self.vp_flat[idx]
        # the policy chooses WHERE; on a foveated model the view scale comes from the foveated
        # scale law, exactly as for PolicySelector (uniform: the table's scale column, 1.0)
        scales = acts[:, 2].contiguous()
        if self.fallback.is_foveated:
            scales, _ = self.fallback.view_scales(
                rollout_scales=ctx.rollout_scales, batch_size=batch_size, device=device)
        return NamedViewpoint(name="policy", centers=acts[:, :2].contiguous(), scales=scales)

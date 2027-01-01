"""Task-agnostic, TrainSpec-driven rollout engine (design doc 07 §3/§6).

This is the shared core of the unified harness: one recurrent glimpse rollout that
every task (distill / ade20k / in1k) drives, with the gradient regime and grad
routing taken from a :class:`~canvit.harness.spec.TrainSpec`. It subsumes
the historical ``train/step.py::training_step`` (distill's rollout) as the special
case ``bptt='chunked'`` + backbone-carrying-grad + ``DistillTask`` — the P1 parity
digest (``9a0100a1a3de3acd``) is the byte-exact regression guard for that case.

Seams (design §3):
  * ``RolloutTask`` — forward one glimpse (``forward_glimpse``), score the readout
    (``step_loss``), and expose the per-image loss for the policy reward
    (``per_image_loss``). The readout type is opaque to the engine.
  * ``Selector`` (from ``train/selector.py``) — where the next glimpse goes.
  * ``JointPolicy`` (optional) — the in-graph policy loss, unchanged from P4b.

Gradient regime (``spec.bptt.mode``):
  * ``none``    — backbone forward under ``no_grad``; only the head/policy carry
                  graph (probe / frozen-model policy). One backward at rollout end.
  * ``full``    — backbone carries grad; ONE backward over the whole rollout
                  (= ``chunked`` with ``chunk_size == n_glimpses``).
  * ``chunked`` — backbone carries grad; TBPTT: backward + detach every
                  ``chunk_size`` glimpses. Length is a fixed ``horizon`` or a
                  stochastic ``continue_prob`` extension (distill).

Grad routing to the backbone is enforced by the caller (via ``requires_grad`` +
the selector's ``feats_detached``); the engine only decides the ``no_grad`` context
of the glimpse forward and the backward cadence.
"""

from __future__ import annotations

import random as _random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import torch
import torch.distributed as dist
from torch import Tensor

from canvit.core import RecurrentState, Viewpoint
from canvit.harness.rollout.selector import RandomSelector, Selector
from canvit.harness.rollout.viewpoint import Viewpoint as NamedViewpoint
from canvit.harness.rollout.viewpoint import ViewpointType
from canvit.harness.spec import BpttSpec

if TYPE_CHECKING:  # heavy import kept off the runtime path
    from canvit.harness.policy.joint import JointPolicy


class GlimpseOut(NamedTuple):
    """What a task returns from ``forward_glimpse``: the opaque ``readout`` that
    ``step_loss``/``per_image_loss`` consume, plus the recurrent state and VPE to
    thread to the next glimpse."""

    readout: Any
    state: RecurrentState
    vpe: Tensor | None


class GlimpseLoss(Protocol):
    """Minimal contract the engine needs from ``step_loss``'s return value."""

    combined: Tensor  # scalar, with grad — the per-glimpse task loss


class TaskLoss(NamedTuple):
    """Convenience concrete :class:`GlimpseLoss` for tasks whose step loss is a single
    scalar (ade20k/in1k). Distill returns its richer ``LossOutput`` (also has
    ``.combined``), so the engine only ever reads ``.combined``."""

    combined: Tensor


class RolloutTask(Protocol):
    """The rollout-facing task seam (design §3.1). The full harness Task protocol
    adds data/eval/checkpoint methods; the engine only needs these three."""

    def forward_glimpse(
        self, *, model: Any, images: Tensor, state: RecurrentState,
        viewpoint: Viewpoint, backbone_no_grad: bool,
    ) -> GlimpseOut: ...

    def step_loss(self, readout: Any) -> Any:  # -> GlimpseLoss (has .combined)
        ...

    def per_image_loss(self, readout: Any) -> Tensor:  # [B], for the policy reward
        ...


@dataclass
class BranchResult:
    """Per-branch outcome the caller uses for logging/metrics (task-specific)."""

    t0_type: ViewpointType
    is_policy: bool
    mean_loss: Tensor          # detached: mean per-glimpse combined loss
    n_steps: int
    final_readout: Any         # last-chunk readout (for task metrics)
    metrics: dict[str, Tensor] = field(default_factory=dict)
    """Optional detached task metrics for this branch (empty unless the task provides
    the hooks): per-glimpse scalars from ``glimpse_metrics`` averaged over the branch,
    merged with one-shot ``final_metrics`` on the last readout. Distill uses these for
    its historical ``full/…`` / ``random/…`` wandb series."""


@dataclass
class RolloutViz:
    """Per-glimpse visualization data collected from branch 0 when ``collect_viz=True``.

    The engine stays task-neutral: it records the viewpoints and calls the task's
    optional ``viz_frame`` hook, whose return value is opaque here (distill returns
    teacher/predicted-scene sample data for the PCA figure; ade20k returns predicted
    masks for the segmentation overlay). Rendering + saving is the task's job.
    """

    viewpoints: list[NamedViewpoint] = field(default_factory=list)
    frames: list[Any] = field(default_factory=list)
    initial: Any = None   # optional task.viz_init(state_init) capture (pre-glimpse panels)


@dataclass
class RolloutResult:
    total_loss: Tensor                          # detached mean over branches
    branches: list[BranchResult] = field(default_factory=list)
    n_glimpses: int = 0
    policy_metrics: dict | None = None          # detached per-step means (joint mode)
    viz: RolloutViz | None = None               # only when collect_viz=True
    policy_grads: list[Tensor | None] | None = None
    """Only with ``grad_split_params``: the POLICY term's share of those params' gradient,
    scaled exactly as it entered ``.grad`` (None per param it does not reach)."""


def _masked_mean(x: Tensor, mask: Tensor | None) -> Tensor:
    """``x.mean()`` (the historical expression) without a mask; else the mean over the
    masked-in rows, 0 when there are none."""
    if mask is None:
        return x.mean()
    return x[mask].mean() if bool(mask.any()) else x.new_zeros(())


def _patcher_of(model: Any) -> Any:
    """The patcher of a pretraining model (``model.patcher``) or of a task wrapper
    (``model.canvit.patcher``); None if there is none."""
    patcher = getattr(model, "patcher", None)
    return patcher if patcher is not None else getattr(getattr(model, "canvit", None), "patcher", None)


def _to_vp(vp: NamedViewpoint) -> Viewpoint:
    return Viewpoint(centers=vp.centers, scales=vp.scales)


def sample_n_glimpses(bptt: BpttSpec, *, rng: _random.Random | Any = _random) -> int:
    """Trajectory length. Fixed ``horizon``, or stochastic TBPTT extension
    (``n=chunk_size``; ``while rand()<continue_prob: n+=chunk_size``) — the latter
    reproduces distill's historical draw byte-for-byte (same ``random.random()``
    call sequence)."""
    if bptt.continue_prob is not None:
        n = bptt.chunk_size
        while rng.random() < bptt.continue_prob:
            n += bptt.chunk_size
        return n
    assert bptt.horizon is not None
    return bptt.horizon


def _extra_candidate_rewards(*, joint: Any, task: Any, model: Any, images: Tensor, state: RecurrentState,
                             vp: Viewpoint, prev_loss: Tensor, amp_ctx: Any) -> tuple[Tensor, Tensor]:
    """Dense QReg: glimpse K uniformly random candidate cells from the state the policy just
    acted in (no grad), measure each one's reward exactly as the taken glimpse's, and discard
    the resulting states -> idx, reward [B, K]. One forward per extra cell on the batch as it
    is (the retinas drawn for this rollout stay valid). The view scale is the taken glimpse's
    (the scale law is the selector's, not the policy's). Ported from branch policy-algos."""
    sel = joint.policy_selector
    K, B = joint.extra_candidates, images.shape[0]
    idx = torch.randint(sel.vp_flat.shape[0], (B, K), device=images.device, generator=sel.generator)
    rewards = []
    with torch.no_grad():
        for k in range(K):
            vpk = Viewpoint(centers=sel.vp_flat[idx[:, k]][:, :2].contiguous(), scales=vp.scales)
            with amp_ctx:
                g = task.forward_glimpse(model=model, images=images, state=state, viewpoint=vpk,
                                         backbone_no_grad=True)
            rewards.append(joint.inline_reward(prev_loss, task.per_image_loss(g.readout).detach()))
    return idx, torch.stack(rewards, dim=1)


def run_rollout(
    *,
    model: Any,
    images: Tensor,
    task: RolloutTask,
    selector: Selector,
    bptt: BpttSpec,
    branches: list[ViewpointType],
    canvas_grid_size: int,
    amp_ctx: Any,
    task_weight: float = 1.0,
    collect_viz: bool = False,
    viz_task: Any = None,
    joint: "JointPolicy | None" = None,
    rng: Any = _random,
    grad_split_params: list[Tensor] | None = None,
) -> RolloutResult:
    """Run every branch's rollout and return the total loss (backward already
    called inside, per the TBPTT cadence — no retain_graph). Mirrors the historical
    ``training_step`` for the distill config so the parity digest is unchanged.

    ``branches`` lists the t0 viewpoint type per branch (design D-D: distill passes
    ``[FULL]*n_full + [RANDOM]*n_random``; ade20k/in1k pass a single element).

    ``task_weight`` (design §4: ``loss = task_weight*task_loss + policy_weight*policy_loss``)
    scales the per-glimpse task loss in the graph; the policy loss is already scaled by
    ``joint.rl_weight`` (== ``policy_weight``). The default 1.0 is byte-exact to the pre-
    weight path (the ``==1.0`` guard makes the parity config hit the identical expression).

    ``grad_split_params`` (diagnostics, log steps only): before each chunk backward, an extra
    ``torch.autograd.grad`` of the chunk's POLICY term alone w.r.t. these params; the sums
    come back as ``RolloutResult.policy_grads``. The training backward itself is unchanged
    (``autograd.grad`` does not touch ``.grad``), so ``.grad - policy_grads`` is the task
    term's share. Costs one extra backward through the policy path on those steps.
    """
    n_branches = len(branches)
    assert n_branches >= 1
    assert bptt.chunk_size >= 1
    device = images.device
    B = images.shape[0]

    core_model = getattr(model, "module", model)
    state_init = core_model.init_state(batch_size=B, canvas_grid_size=canvas_grid_size)

    # Multi-retina patcher: each sample's retina, drawn uniformly and held for all its
    # glimpses (every branch of this step sees the same images with the same retinas).
    # torch's global CPU RNG, seeded per rank. A single-retina patcher draws nothing, and
    # neither does one whose retina a downstream task fixed (`fix_retina`).
    patcher = _patcher_of(core_model)
    n_retinas = getattr(patcher, "n_retinas", 1)
    draw_retinas = n_retinas > 1 and getattr(patcher, "fixed_retina", None) is None
    if draw_retinas:
        patcher.set_retinas(torch.randint(n_retinas, (B,)))

    # Optional hook: the bound task's own length for this step (visual search draws it from (seed, step), in
    # frozen 'none' runs too), in place of the spec's. Absent (every other task): the draw as before.
    n_glimpses = getattr(task, "rollout_length", None)
    if n_glimpses is None:
        n_glimpses = sample_n_glimpses(bptt, rng=rng)
    elif n_glimpses < 1:
        raise ValueError(f"task.rollout_length={n_glimpses} must be >= 1")
    elif joint is not None and n_glimpses < 2:
        # t0 is the fixed anchor without a policy loss; the policy terms are scaled by n / (n - 1).
        raise ValueError(f"task.rollout_length={n_glimpses}: a trained policy needs at least 2 glimpses")
    # DDP: each rank samples independently; broadcast so all ranks call backward()
    # the same number of times (else NCCL allreduce deadlocks).
    if dist.is_available() and dist.is_initialized():
        n_t = torch.tensor(n_glimpses, device=device)
        dist.broadcast(n_t, src=0)
        n_glimpses = int(n_t.item())

    # Backward cadence: 'none'/'full' => one backward at the end; 'chunked' => every
    # chunk_size glimpses. 'none' additionally runs the backbone forward under no_grad.
    backbone_no_grad = bptt.mode == "none"
    eff_chunk = n_glimpses if bptt.mode in ("none", "full") else bptt.chunk_size

    pol_acc = {"loss": torch.zeros((), device=device), "reward": torch.zeros((), device=device), "n": 0}
    split_grads: list[Tensor | None] | None = (
        [None] * len(grad_split_params) if grad_split_params is not None else None)

    def _split_policy_grad(chunk_pol: Tensor | None) -> None:
        """Accumulate the policy term's gradient for ``grad_split_params`` (see docstring)."""
        if split_grads is None or chunk_pol is None or not chunk_pol.requires_grad:
            return
        assert grad_split_params is not None
        gs = torch.autograd.grad(chunk_pol / n_glimpses / n_branches, grad_split_params,
                                 retain_graph=True, allow_unused=True)
        for i, g in enumerate(gs):
            if g is not None:
                split_grads[i] = g if split_grads[i] is None else split_grads[i] + g
    results: list[BranchResult] = []
    # Viz is collected from branch 0 only (sample 0 inside the task's hook), matching
    # the historical training_step. Off by default => the parity path never touches it.
    # Hooks live on the RUN-level task (which also owns render_viz), not the per-batch
    # bound task the engine otherwise talks to — hence the explicit ``viz_task``.
    _viz_owner = viz_task if viz_task is not None else task
    viz_hook = getattr(_viz_owner, "viz_frame", None) if collect_viz else None
    viz = RolloutViz() if viz_hook is not None else None

    def _viz_capture(branch_idx: int, gout: GlimpseOut, vp_named: NamedViewpoint,
                     vp: Viewpoint, L: Any) -> None:
        if viz is None or branch_idx != 0:
            return
        viz.viewpoints.append(vp_named)
        viz.frames.append(viz_hook(model=model, images=images, gout=gout, viewpoint=vp, loss=L))

    # Optional per-glimpse task-loss weight (visual search's `supervise='last'`). Absent
    # (every other task) => weight 1.0 and the identical expression as before.
    sw_hook = getattr(task, "step_weight", None)
    # Optional per-trial reward mask [B] bool (visual search: target-absent trials carry no
    # policy reward). Absent (every other task) => the policy calls below are unchanged.
    rmask: Tensor | None = getattr(task, "reward_mask", None)
    mask_kw = {} if rmask is None else {"mask": rmask}

    def _tw_loss(L: Any, t: int) -> Tensor:
        """The per-glimpse task loss scaled by ``task_weight`` (design §4). The
        ``== 1.0`` guard makes the default/parity path hit the identical expression as
        before (no float multiply), so the digest ``9a0100a1a3de3acd`` is preserved."""
        lf = L.combined.float()
        if sw_hook is not None:
            lf = lf * sw_hook(t, n_glimpses)
        return lf if task_weight == 1.0 else task_weight * lf

    def run_branch(t0_type: ViewpointType, branch_idx: int = 0) -> BranchResult:
        # Joint mode: pick this branch's selector. Policy branches are FULL-anchored
        # and carry the in-graph policy loss; non-policy branches run pure-random.
        if joint is not None:
            sel, is_policy = joint.branch_selector(t0_type, branch_idx)
            if is_policy:
                t0_type = ViewpointType.FULL
        else:
            sel, is_policy = selector, False
        prev_pi_loss: Tensor | None = None
        # VPG (terminal reward): the per-step policy aux, buffered until rollout end.
        # Empty for the historical inline-credit objectives (QReg/PG).
        defer = is_policy and joint is not None and joint.defers_credit
        # SAC: deferred to the episode end like VPG, but with the per-glimpse reward.
        step_rewards = defer and joint is not None and joint.needs_step_rewards
        traj: list[dict[str, Tensor]] = []
        # Optional saccade cost (PG with any reward, QReg; refused for VPG by build_policy):
        # the length of each policy saccade, measured from the previous glimpse centre (t0's
        # FULL view sits at the scene centre). Off => nothing is measured, the path is unchanged.
        measure_saccades = is_policy and joint is not None and joint.saccade_cost.active
        prev_centre: Tensor | None = None
        sacc_len: Tensor | None = None  # [B] this glimpse's saccade length (measure_saccades only)
        # Stage 2 (beta-conditioned policy): the task's per-trial beta [B], drawn at bind.
        beta_kw: dict[str, Tensor] = {}
        if measure_saccades and joint is not None and joint.saccade_cost.conditioned:
            beta = getattr(task, "saccade_beta", None)
            assert beta is not None, "a beta-conditioned saccade cost needs the task's per-trial saccade_beta"
            beta_kw = {"saccade_beta": beta}
        # presence_reward (visual search): p(correct present/absent answer) after the previous glimpse.
        presence = is_policy and joint is not None and joint.presence_reward != "none"
        prev_p: Tensor | None = None
        p_fn = None
        if presence:
            p_fn = task.logit_correct if joint.presence_reward_form == "logit" else task.p_correct  # type: ignore
        sac_prev: dict[str, Tensor] = {}  # SAC: the previous policy step, for its critic term

        # Optional per-glimpse task metrics (distill's scene/cls sub-losses), summed
        # here and averaged over the branch below. Absent hook => untouched fast path.
        gm_hook = getattr(task, "glimpse_metrics", None)
        acc: dict[str, Tensor] = {}

        def _acc(L: Any) -> None:
            if gm_hook is None:
                return
            for k, v in gm_hook(L).items():
                acc[k] = v if k not in acc else acc[k] + v

        ctx = sel.start_rollout(t0_type=t0_type, batch_size=B, device=device)
        # Target conditioning for a FiLM-conditioned scorer (visual search). Tasks without
        # the hook leave the context untouched.
        cond_fn = getattr(task, "policy_cond", None)
        if cond_fn is not None:
            ctx.cond = cond_fn
        map_fn = getattr(task, "policy_map", None)  # a scorer reading the task's map (visual search's cosine map)
        if map_fn is not None:
            ctx.task_map = map_fn

        # Pre-glimpse capture (initial scene/canvas panels), branch 0 only.
        if viz is not None and branch_idx == 0:
            viz_init = getattr(_viz_owner, "viz_init", None)
            if viz_init is not None:
                viz.initial = viz_init(model=model, images=images, state=state_init)

        # t0 forward
        with amp_ctx:
            vp0_named = sel.select(vp_type=t0_type, ctx=ctx, t=0, batch_size=B, device=device, state=state_init)
            vp0 = _to_vp(vp0_named)
            gout = task.forward_glimpse(
                model=model, images=images, state=state_init, viewpoint=vp0, backbone_no_grad=backbone_no_grad,
            )
            L = task.step_loss(gout.readout)
        _viz_capture(branch_idx, gout, vp0_named, vp0, L)
        _acc(L)
        if measure_saccades:
            prev_centre = vp0.centers.detach().float()
        if is_policy and (not defer or step_rewards):  # seed the reward denominator with the FULL-anchor loss
            prev_pi_loss = task.per_image_loss(gout.readout).detach()
        if presence:
            prev_p = p_fn(gout.readout)

        chunk_loss = _tw_loss(L, 0)
        chunk_pol: Tensor | None = None  # the policy terms inside chunk_loss (grad split only)
        total_detached = L.combined.detach().float()
        n_steps = 1
        state = gout.state
        final_readout = gout.readout

        # chunk_size==1: t0 is already a complete chunk.
        if eff_chunk == 1:
            (chunk_loss / n_glimpses / n_branches).backward()
            if n_glimpses > 1:
                state = gout.state.detached()
                chunk_loss = torch.zeros((), device=device)

        for t in range(1, n_glimpses):
            vp_named = sel.select(vp_type=ViewpointType.RANDOM, ctx=ctx, t=t, batch_size=B, device=device, state=state)
            vp = _to_vp(vp_named)
            with amp_ctx:
                gout = task.forward_glimpse(
                    model=model, images=images, state=state, viewpoint=vp, backbone_no_grad=backbone_no_grad,
                )
                L = task.step_loss(gout.readout)

            chunk_loss = chunk_loss + _tw_loss(L, t)
            _viz_capture(branch_idx, gout, vp_named, vp, L)
            _acc(L)

            if is_policy:
                assert joint is not None
                aux = sel.last_aux  # type: ignore[attr-defined]
                assert aux is not None, "policy selector produced no aux for a RANDOM glimpse"
            if measure_saccades:
                assert prev_centre is not None
                centre = vp.centers.detach().float()  # [B, 2] (cy, cx) in [-1, 1]
                sacc_len = (centre - prev_centre).norm(dim=-1)
                prev_centre = centre
            if is_policy and step_rewards:
                # SAC, all inline (memory independent of the trajectory length). The actor term
                # needs only the critics at the state the action was taken from (`state`, not yet
                # advanced); the critic term of the PREVIOUS step needs this state as s_{t+1}, so
                # it is built now, one glimpse late; the last step's (y = r) at the last glimpse.
                # Both with the inline objectives' n/(n-1) factor: a mean over the policy steps.
                assert joint is not None and aux is not None and prev_pi_loss is not None
                scale = n_glimpses / (n_glimpses - 1)
                feats_t = joint.critic_feats(state)
                logp_t = torch.log_softmax(aux["scores"].detach().float(), dim=1)
                cur_pi = task.per_image_loss(gout.readout).detach()
                raw_r = joint.inline_reward(prev_pi_loss, cur_pi)
                prev_pi_loss = cur_pi
                with amp_ctx:
                    term = joint.sac_actor_step(scores=aux["scores"], feats=feats_t) * scale
                # The critics read detached features, so their graph is independent of everything
                # else: backward each critic term at once (same gradient as inside the chunk's
                # backward; only one twin-critic graph is alive at a time).
                critic_now = torch.zeros((), device=device)
                pending = []
                if sac_prev:
                    pending.append(dict(sac_prev, next_feats=feats_t, next_logp=logp_t))
                sac_prev = {"feats": feats_t, "flat_idx": aux["flat_idx"], "r": joint.sac_reward(raw_r)}
                if t == n_glimpses - 1:
                    pending.append(dict(sac_prev))
                for kw in pending:
                    with amp_ctx:
                        c = joint.sac_critic_term(**kw)
                    (c * scale / n_glimpses / n_branches).backward()
                    critic_now = critic_now + c.detach()
                chunk_loss = chunk_loss + term
                if split_grads is not None:
                    chunk_pol = term if chunk_pol is None else chunk_pol + term
                pol_acc["loss"] = pol_acc["loss"] + term.detach() / scale + critic_now
                pol_acc["reward"] = pol_acc["reward"] + _masked_mean(raw_r, rmask).detach()
                pol_acc["n"] += 1
                if t == n_glimpses - 1:
                    joint.sac_end_rollout()
            elif is_policy and defer:
                # VPG: buffer this action's logits + V(s_t); the reward is only known at
                # the LAST glimpse, so the loss is built below (still inside the loop, so
                # it joins the FINAL chunk's backward — see the `t == n_glimpses - 1` block).
                assert joint is not None and aux is not None
                traj.append({"scores": aux["scores"], "flat_idx": aux["flat_idx"],
                             "value": joint.state_value(aux["feats"]) if joint.needs_value else None})
                if measure_saccades:
                    traj[-1]["saccade_len"] = sacc_len
            elif is_policy:
                assert joint is not None and prev_pi_loss is not None and aux is not None
                cur_pi = task.per_image_loss(gout.readout).detach()
                reward = joint.inline_reward(prev_pi_loss, cur_pi)
                extra_kw = {}
                if joint.extra_candidates > 0:  # dense QReg: K more cells glimpsed from the SAME state
                    e_idx, e_rew = _extra_candidate_rewards(
                        joint=joint, task=task, model=model, images=images, state=state, vp=vp,
                        prev_loss=prev_pi_loss, amp_ctx=amp_ctx)
                    extra_kw = {"extra_idx": e_idx, "extra_reward": e_rew}
                prev_pi_loss = cur_pi
                if presence:
                    assert prev_p is not None
                    cur_p = p_fn(gout.readout)
                    extra_kw["presence_delta"] = cur_p - prev_p
                    prev_p = cur_p
                if aux.get("ref_scores") is not None:  # search --cfg.policy-kl-gaze
                    extra_kw["ref_scores"] = aux["ref_scores"]
                ploss = joint.glimpse_loss(depth=t, scores=aux["scores"], flat_idx=aux["flat_idx"], reward=reward,
                                           **mask_kw, **extra_kw, **({"saccade_len": sacc_len, **beta_kw}
                                                                     if measure_saccades else {}))
                # chunk_loss is divided by n_glimpses below, but there are only
                # n_glimpses-1 POLICY glimpses (t0 is the anchor and carries no policy
                # loss). Undo that division and re-normalize by the policy count, so the
                # policy term is the MEAN over depths -- which is what the reference does:
                # `rl_train.rollout_and_loss` cats all depths into one [horizon*B, A]
                # tensor and takes a single `F.mse_loss`, i.e. one mean over horizon*B.
                #
                # Without this the harness's scorer gradient was exactly
                # (n_glimpses-1)/n_glimpses = 0.8x the reference's at horizon 4 -- a 20%
                # smaller effective policy LR at the same nominal `policy_lr`, so the
                # scorer was systematically under-trained at a fixed step budget. VPG
                # already compensated for the same division (see the `* n_glimpses` in the
                # deferred-credit branch below); the inline QReg/PG path did not.
                #
                # Only the GRAPH term is rescaled; `pol_acc["loss"]` keeps the raw
                # per-depth loss so the logged `policy_loss` series stays on the same scale
                # as earlier harness runs and as rl_train's logged `train_loss`.
                chunk_loss = chunk_loss + ploss * (n_glimpses / (n_glimpses - 1))
                if split_grads is not None:
                    term = ploss * (n_glimpses / (n_glimpses - 1))
                    chunk_pol = term if chunk_pol is None else chunk_pol + term
                pol_acc["loss"] = pol_acc["loss"] + ploss.detach()
                pol_acc["reward"] = pol_acc["reward"] + _masked_mean(reward, rmask).detach()
                pol_acc["n"] += 1

            if defer and not step_rewards and traj and t == n_glimpses - 1:
                # Terminal reward: R = -(per-image task loss of the LAST glimpse), the
                # analogue of autoreg's R = -CE(final logits). Built HERE, before the
                # chunk backward, rather than after the loop: with
                # policy_grad_to_backbone=True the scorer's graph hangs off backbone
                # activations that the task backward frees, so a separate later backward
                # would raise. Folding it into chunk_loss keeps ONE backward per chunk.
                assert joint is not None
                reward = -task.per_image_loss(gout.readout).detach()
                # chunk_loss is divided by n_glimpses below, but vpg_loss already sums over
                # T and means over B (autoreg does NOT divide its RL loss by T). Pre-multiply
                # so the division cancels and `policy_weight` means the same thing at any
                # horizon.
                ploss = joint.trajectory_loss(
                    scores=torch.stack([a["scores"] for a in traj], dim=1),
                    flat_idx=torch.stack([a["flat_idx"] for a in traj], dim=1),
                    values=torch.stack([a["value"] for a in traj], dim=1) if joint.needs_value else None,
                    reward=reward, **mask_kw,
                    **({"saccade_len": torch.stack([a["saccade_len"] for a in traj], dim=1)}
                       if measure_saccades else {}), **beta_kw,
                ) * n_glimpses
                chunk_loss = chunk_loss + ploss
                if split_grads is not None:
                    chunk_pol = ploss if chunk_pol is None else chunk_pol + ploss
                pol_acc["loss"] = pol_acc["loss"] + ploss.detach() / n_glimpses
                pol_acc["reward"] = pol_acc["reward"] + _masked_mean(reward, rmask)
                pol_acc["n"] += 1

            total_detached = total_detached + L.combined.detach().float()
            final_readout = gout.readout
            n_steps += 1

            is_chunk_end = ((t + 1) % eff_chunk == 0)
            is_last = (t == n_glimpses - 1)
            if is_chunk_end:
                _split_policy_grad(chunk_pol)
                (chunk_loss / n_glimpses / n_branches).backward()  # no retain_graph
                chunk_pol = None
                if not is_last:
                    state = gout.state.detached()
                    chunk_loss = torch.zeros((), device=device)
                else:
                    state = gout.state
            else:
                state = gout.state

        # A trailing partial chunk (n_glimpses not a multiple of eff_chunk) still
        # needs its backward. For distill (chunk_size divides its stochastic length
        # by construction) this never fires, so the parity path is unaffected.
        if n_glimpses % eff_chunk != 0:
            _split_policy_grad(chunk_pol)
            (chunk_loss / n_glimpses / n_branches).backward()
        if is_policy and joint is not None:
            joint.end_rollout()  # per_rollout entropy dual step; a no-op otherwise

        metrics = {k: v / n_steps for k, v in acc.items()}
        fm_hook = getattr(task, "final_metrics", None)
        if fm_hook is not None:  # one-shot metrics on the last readout (distill's cos-sims)
            metrics.update(fm_hook(final_readout))

        return BranchResult(
            t0_type=t0_type, is_policy=is_policy,
            mean_loss=total_detached / n_steps, n_steps=n_steps, final_readout=final_readout,
            metrics=metrics,
        )

    for branch_idx, t0 in enumerate(branches):
        results.append(run_branch(t0, branch_idx))

    total_loss = torch.stack([r.mean_loss for r in results]).mean()

    policy_metrics = None
    if joint is not None and pol_acc["n"] > 0:
        n = pol_acc["n"]
        policy_metrics = {
            "policy_loss": pol_acc["loss"] / n,
            "reward_frac": pol_acc["reward"] / n,
            "prime_on_policy": joint.policy_selector.prime_on_policy,
        }
        # The objective's own detached diagnostics (VPG: entropy / value / adv_std / the
        # two loss terms; inline PG: the policy branch's entropy and alpha, set in end_rollout).
        # NB `reward_frac` is a genuine FRACTION only for the inline objectives; under VPG
        # the reward is the raw terminal `-per_image_loss`, so the series is on a different
        # scale (~-0.7 for the ade20k probe, not ~+0.03).
        policy_metrics.update(joint.last_step)

    if draw_retinas:
        patcher.set_retinas(None)  # a later forward must choose its retinas explicitly
    return RolloutResult(
        total_loss=total_loss, branches=results, n_glimpses=n_glimpses,
        policy_metrics=policy_metrics, viz=viz, policy_grads=split_grads,
    )


__all__ = [
    "BranchResult",
    "GlimpseOut",
    "RolloutResult",
    "RolloutViz",
    "RolloutTask",
    "TaskLoss",
    "run_rollout",
    "sample_n_glimpses",
]

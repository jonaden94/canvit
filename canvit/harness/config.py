"""Config shared by every task: the foveated view-scale law and the joint task+policy
(RL) recipe. Both are referenced by all three task configs, so they live with the
harness rather than in any one task's folder.

Each task's OWN config sits in its own folder: ``distill/config.py::Config``,
``ade20k/config.py::Ade20kConfig``, ``in1k/config.py::In1kConfig``.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass
class FoveatedScaleConfig:
    """How the per-glimpse view scale is sampled for the foveated/square patchers.

    The foveation window is ``fix_size = scale * H``. The FULL start glimpse is
    always centered; its scale is ``fixed_scale`` in ``mode='fixed'`` (so it
    matches every other glimpse) and ``1`` in ``per_rollout``/``per_glimpse`` (a
    full-image anchor). RANDOM glimpses draw their scale per ``mode``: a single
    ``fixed_scale`` (``fixed``), one scale frozen across the rollout
    (``per_rollout``), or a fresh scale each glimpse (``per_glimpse``). The
    uniform patcher path is unaffected by this config.
    """

    mode: Literal["fixed", "per_rollout", "per_glimpse"] = "fixed"
    """``fixed``: one constant scale everywhere (= current full-image training).
    ``per_rollout``: one scale per rollout (per image), held across its glimpses.
    ``per_glimpse``: a fresh scale every glimpse."""
    distribution: Literal["uniform", "safebox"] = "uniform"
    """Sampled-scale distribution (ignored when ``mode='fixed'``). ``uniform``:
    ``scale ~ U(min_scale, max_scale)`` with centers uniform over ``[-1,1]^2``
    (``max_scale > 1`` allows zoom-out). ``safebox``: reuse the uniform-patcher
    safe-box joint sampler (center coupled to scale, no overshoot, ``scale<=1``)."""
    fixed_scale: float = 1.0
    """Scale used when ``mode='fixed'`` (1.0 = full-image foveation)."""
    min_scale: float = 0.5
    max_scale: float = 1.0
    """Sampled-scale range (scale units = fraction of the image side)."""


@dataclass
class JointPolicyConfig:
    """Joint task+policy training (unification P4b): learn a ViewpointScorer *while*
    the distill task trains, driving the glimpses from the policy's candidate grid.

    A policy is built iff the run's ``TrainSpec`` asks for one (``train_policy`` or
    ``policy_weight > 0``); with no policy the loop builds the historical RandomSelector
    and behaves byte-for-byte like pre-P4b pretraining (the parity gate). When a policy
    IS trained, the exploratory glimpses (t>=1) of the policy branches come from
    the scorer's discrete candidate grid via ε-greedy (QReg) or on-policy sampling
    (PG); the per-glimpse reward is the fractional reduction in per-image distill MSE
    (master plan §3), standardized per depth. The action space is the fixation grid
    for foveated/square models and the safe-box grid for uniform.
    """

    rl_weight: float = 1.0
    """Scale on the policy loss added to the per-glimpse distill loss."""
    feats_detached: bool = True
    """Detach the canvas state feeding the scorer, so the policy gradient reaches
    ONLY the scorer (backbone/head shaped purely by the distill loss). False couples
    them: the policy loss also reshapes the backbone ('glimpse-plannable' features),
    more ambitious and more memory (backbone activations enter the policy graph)."""
    select_bn_eval: bool = True
    """Pick the glimpse with a separate EVAL-mode forward of the scorer ("BN mode (b)").

    **DEFAULT since 2026-07-30 (owner-approved): this is the configuration that reproduces
    the published qband checkpoints.** Measured on full ADE20K val at the last step, scored
    by the eval validated against all 8 published policies:

        harness mode (b) : CE 0.6876 / 0.6865   mIoU t4 44.80 / 44.90
        harness mode (a) : CE 0.6865 / 0.6869   mIoU t4 44.81 / 44.61
        band, last step  : CE 0.6863             mIoU t4 44.91

    The scorer's one BatchNorm makes train-mode selection normalize on batch statistics
    where the reference uses running statistics — 45.7% of chosen glimpses differ. It is
    also the train/deploy-consistent choice: deployment always selects under eval-mode BN,
    so mode (a) trained on a state distribution the deployed policy never visits.

    Costs one extra scorer forward per glimpse (~9% step time, backbone path untouched).
    `--rl.no-select-bn-eval` restores mode (a). The `run_rollout` parity digest is
    unaffected either way: it is measured with no policy attached."""
    keep_random_branch: bool = False
    """False (default): every branch is a policy branch (all t>=1 glimpses are the
    policy's grid picks; the distill loss trains on exactly those states). True:
    the FULL-start branches become policy branches while the RANDOM-start branches
    stay pure continuous-random (distill-only, no policy loss) for broad view
    coverage — needs n_full_start_branches>=1 and n_random_start_branches>=1."""
    second_branch: Literal["none", "random_start", "center_start"] | None = None
    """None (default): branches come from the task (``n_full_start_branches`` /
    ``n_random_start_branches``) and ``keep_random_branch`` decides which are policy branches.
    Set: exactly one policy branch (center start, then policy glimpses) plus the given second
    branch, which takes random glimpses and no policy loss: ``none`` = no second branch,
    ``random_start`` = random start, ``center_start`` = center start. Overrides the task's
    branch counts; not combinable with ``keep_random_branch``."""

    # Objective
    objective: Literal["qreg", "pg", "vpg", "sac"] = "qreg"
    """``qreg``/``pg``: the CanViT-PyTorch-RL recipes (per-glimpse fractional reward,
    EMA-standardized). ``vpg``: vanilla policy gradient with a learned V(s) baseline and a
    TERMINAL reward — the ``autoreg_tryout`` recipe (see :class:`~canvit.train.rl.VPG`).
    ``vpg`` targets the FOVEATED/SQUARE patcher (the only kind autoreg ever ran: a pure
    fixation heatmap, no scale dimension, centred t0), forces ``dueling=True`` (that is
    where V(s) lives), and is incompatible with ``bptt.mode='chunked'`` +
    ``policy_grad_to_backbone=True``."""
    prime_on_policy: float = 0.5
    """QReg ε-greedy: fraction of glimpses taken by the net's argmax (rest = a random
    candidate). Ramped 0 -> this over ``policy_warmup_steps`` (the ε-curriculum)."""
    dueling: bool = True
    entropy_bonus: float = 0.01
    entropy_target: float | None = 1.0
    alpha_lr: float = 0.05
    # PG entropy dual ascent: log(alpha) += alpha_lr * (entropy_target - mean entropy), clipped.
    # The same update as FoAViS Appendix J (lambda <- lambda * exp(eta (H* - H))), in log space.
    # None = the historical behaviour, so no existing run changes.
    entropy_alpha_init: float | None = None
    """Initial alpha. None = ``entropy_bonus`` (historical). FoAViS: 1e-3."""
    entropy_alpha_min: float | None = None
    """Lower clip of alpha. None = ``entropy_bonus`` (historical: init and floor coincide). FoAViS: 1e-6."""
    entropy_alpha_max: float | None = None
    """Upper clip of alpha. None = ``rl.ALPHA_MAX`` = 10 (historical). FoAViS: 0.1."""
    entropy_update: Literal["per_glimpse", "per_rollout"] = "per_glimpse"
    """``per_glimpse`` (historical): one dual step per policy glimpse, i.e. T-1 per training
    step, each on that glimpse's batch-mean entropy. ``per_rollout`` (FoAViS): one step per
    rollout on the entropy averaged over its decision steps."""
    policy_warmup_steps: int = 0
    """Steps to ramp prime_on_policy 0 -> its target (0 = constant target from step 0)."""
    qreg_extra_candidates: int = 0
    """``qreg``: dense QReg -- K extra random cells glimpsed (no grad) from each policy state
    and regressed on with their measured rewards, besides the taken one. 0 = the recipe;
    costs K more glimpse forwards per policy glimpse."""
    sac_gamma: float = 0.99
    """``sac``: discount of the soft Bellman target over glimpses (the paper's 0.99)."""
    sac_target_tau: float = 0.005
    """``sac``: Polyak rate of the target critics per training step (Haarnoja et al.)."""
    sac_target_entropy: float | None = None
    """``sac``: entropy the temperature steers the policy to, in nats. None = the paper's
    0.98 * log|A| (near uniform). The temperature's step size is ``alpha_lr``."""
    sac_alpha_init: float = 1.0
    """``sac``: initial temperature (SAC's 1.0)."""

    # Reward, and how it is centred and scaled before it multiplies log pi (or is regressed,
    # QReg). "default" resolves to each objective's historical behaviour (see
    # `canvit.harness.policy.rl.resolve_reward`), so no existing run changes. Combinations an
    # objective cannot honour are refused when the policy is built.
    reward: Literal["default", "fractional", "difference", "terminal"] = "default"
    """``fractional``: (L_{t-1} - L_t) / L_{t-1}, credited to the action that chose glimpse t
    (qreg/pg default). ``difference``: L_{t-1} - L_t, same credit (FoAViS's per-step reward).
    ``terminal``: -L_T of the last glimpse, given to every action (vpg default; Haoze's
    search default). L is the task's ``per_image_loss``."""
    reward_center: Literal["default", "none", "running_mean", "batch_mean"] = "default"
    """``running_mean``: subtract an EMA of the reward, one per depth (qreg/pg default, the
    mean half of ``RunningNorm``). ``batch_mean``: subtract the batch mean at each step
    (FoAViS ``per_step``). ``none``: no centring."""
    reward_scale: Literal["default", "none", "running_std", "batch_std", "ema_abs"] = "default"
    """``running_std``: divide by the EMA std, one per depth (qreg/pg default, the std half of
    ``RunningNorm``). ``batch_std``: divide by the batch std at each step (FoAViS
    ``per_step``). ``ema_abs``: divide by an EMA of the mean absolute reward and clip to +-10
    (Haoze). ``none``: no scaling."""

    # Optional per-saccade cost (objective='pg' with any reward, 'qreg'; refused for 'vpg').
    # d = Euclidean distance between consecutive glimpse centres in [-1, 1] units (scene width 2;
    # the first saccade starts at t0's scene centre). "none" (default) leaves every run unchanged.
    efference_copy: bool = False
    """Give the policy where it looks NOW: one extra scorer input channel, a Gaussian bump (sigma one policy
    cell) at the current fixation centre (the scene centre before the first policy glimpse), next to the
    unchanged canvas feature groups. Without it the policy sees only the canvas, which shows every glimpse
    so far but not which one is the current fixation (needed to learn short saccades under a saccade
    cost). Off (default): every run unchanged. Refused for SAC and policy tokens."""
    saccade_prior: Literal["none", "human", "human_pooled"] = "none"
    """``human``: the policy's scores are added to the log of a prior over saccade LENGTH (human
    COCO-Search18 train statistics per saccade index; ``human_pooled``: one histogram for all), and PG is
    regularised by KL(policy || prior) instead of the entropy, see ``harness/policy/saccade_prior.py``. Fixation
    grids of 32x32 only, objective='pg'. ``none`` (default): every run unchanged."""
    saccade_prior_kl: float = 2.0
    """KL budget in nats on the reward-carrying trials: alpha grows while the mean KL is above it, decays below."""
    saccade_prior_scales: tuple[float, ...] = ()
    """Budget-conditioned prior: one prior per scale s (human lengths x s); each training trial draws one, the policy
    sees log s on its FiLM cue (search), and one price table per s holds that budget's average. () = one human prior."""
    saccade_prior_scale_eval: float = 1.0
    """The budget used at validation / deploy (must be one of ``saccade_prior_scales``)."""
    saccade_prior_lr: float = 0.0
    """Step of the per-bin price that holds the AVERAGE length histogram at the human one (0 = no price)."""
    saccade_prior_mode: Literal["output", "loss"] = "output"
    """``output`` (exp45): the log prior (and price) is added to the scores. ``loss``: the prior enters ONLY the
    training loss; the scorer's own scores choose the fixation, in training and at inference. The average length
    histogram of the batch is then held at the human one by a differentiable penalty lambda_t * KL(avg || human)
    per saccade index, lambda_t by dual ascent (``saccade_hist_kl``, ``saccade_hist_lr``)."""
    saccade_prior_reg: Literal["kl", "entropy"] = "kl"
    """``loss`` mode, the per-trial regulariser: KL(policy || prior) with budget ``saccade_prior_kl`` (as exp45), or
    the plain entropy target of PG (``entropy_target``)."""
    saccade_hist_kl: float = 0.01
    """``loss`` mode: the budget (nats) of KL(batch-average length histogram || human) per saccade index."""
    saccade_hist_lr: float = 1.0
    """``loss`` mode: step of lambda_t (lambda_t += lr * (KL - budget), clamped to [0, 1000])."""
    saccade_hist_ema: float = 0.0
    """``loss`` mode: momentum of a running average of the batch histograms. 0: the penalty is KL(batch avg || human),
    whose finite-batch noise (about (K-1)/2B nats for sharp trials) penalises sharp policies. > 0: the per-bin gradient
    is log(running avg / human) applied to the batch's mass (the gradient of KL(running avg || human) w.r.t. this
    batch), and lambda's dual step reads the running KL."""
    saccade_hist_lambda0: float = 0.0
    """``loss`` mode: the initial lambda_t (with ``saccade_hist_lr`` 0: a fixed penalty weight)."""
    retino_bias: bool = False
    """A learned gaze-centred bias field added to the fixation scores (``harness/policy/retino_bias.py``): one weight
    map per saccade index over the offset from the current fixation, trained with the policy. Needs a fixation grid and
    the current fixation (efference_copy or a saccade_prior). Off (default): unchanged."""
    efcopy_form: Literal["bump", "eccentricity"] = "bump"
    """The efference copy's map: ``bump`` (a Gaussian at the current fixation) or ``eccentricity`` (each cell's
    distance from the current fixation, i.e. the map in gaze-centred coordinates)."""
    saccade_cost: Literal["none", "log"] = "none"
    """``log``: c(d) = log(1 + d / r), r = ``saccade_cost_r`` (default: half a policy-grid cell) — the
    form that fits human saccade lengths best post hoc; with a large r it is linear in d (the
    separate ``linear`` form was dropped 2026-11-26, Valentin). ``none``: no cost, nothing measured."""
    saccade_cost_r: float | None = None
    """r of the ``log`` cost in scene units ([-1, 1], scene width 2). None (default) = half a policy-grid
    cell, 1 / centers_per_axis (1/32 on a 32x32 grid, 1/8 on 8x8); set it to keep the cost's
    shape fixed across grids."""
    saccade_cost_weight: float = 0.0
    """beta (``standardized``) or lambda (``raw``). 0 with a form set: saccade lengths and costs
    are logged (policy/saccade_len, policy/saccade_cost) but the target is unchanged."""
    saccade_cost_combine: Literal["standardized", "raw"] = "standardized"
    """``standardized``: action t's target = the standardised reward - weight * z_batch(c_t);
    unit-free, so the weight keeps its meaning while the terminal reward shrinks ~10x over
    training. ``raw``: target = standardise(R - weight * sum_t c_t) for a terminal reward,
    standardise(r_t - weight * c_t) for a per-glimpse one; the cost in reward units."""
    saccade_cost_beta_mode: Literal["fixed", "conditioned"] = "fixed"
    """``fixed`` (stage 1): every trial uses beta = ``saccade_cost_weight``. ``conditioned``
    (stage 2): each training trial draws beta ~ U[0, saccade_cost_weight] and the policy gets
    beta as an input next to its FiLM cue (FiLM-conditioned scorers only, i.e. search;
    ``standardized`` only), so one run covers every beta in that range."""
    saccade_cost_beta_eval: float = 0.0
    """``conditioned`` only: the beta given to the policy at validation / deploy (all trials).
    Override it at ``harness.evaluate`` to score one checkpoint at several betas."""

    # VPG only (objective="vpg"); ignored by qreg/pg. Defaults = autoreg exp12's values.
    vpg_entropy_bonus: float = 5e-3
    """FIXED entropy weight (autoreg ``rl_entropy_weight``). Separate from ``entropy_bonus``
    because that one doubles as PG's dual-ascent alpha init/floor and VPG has no dual."""
    vpg_reinforce_weight: float = 1.0
    vpg_baseline_weight: float = 1.0
    vpg_normalize_advantage: bool = True
    """Normalize the advantage per timestep across the batch (autoreg exp12: True)."""
    vpg_value_bias_init: float | None = None
    """Warm-start for V(s)'s output bias. autoreg uses -log(num_classes); that is wrong
    here (a policy run starts from a pretrained probe at CE ~0.8, not chance ~5.0), so the
    default leaves torch's init."""

    # Action space / scorer net
    centers_per_axis: int = 16
    scales: tuple[float, ...] = (0.5, 0.25)
    """Uniform-patcher candidate scales; ignored for foveated/square (fixation grid)."""
    width: int = 128
    block_layers: int = 3
    policy_levels: int = 6
    """U-Net depth of the canvas scorer (and SAC's critics): 6 (default, historical) pools 32 -> 1;
    3 stops at 8x8 (on ADE20K as good as 6, half the parameters)."""
    policy_readout: Literal["unet", "local"] = "unet"
    """Scorer body — how much of the scene ONE candidate's score sees.

    ``unet`` (default, historical): a ConvNeXt-V2 U-Net pooling 32->1, so every score is
    conditioned on a global bottleneck. ``local``: score each candidate straight off the
    (purely per-token) Frontend map with a 1x1 conv, so a candidate's score depends only on
    its own canvas cell — the ``autoreg_tryout`` policy head (``Linear(D,1)`` per state
    token). ``block_layers`` is unused under ``local``.

    Exact one-cell-per-score alignment needs ``centers_per_axis=32`` (the POLICY_GRID the
    features arrive on); coarser grids interpolate a 2x2 neighbourhood. autoreg's heatmap
    was defined ON its state grid, so 32 is the faithful setting."""
    feature_groups: tuple[str, ...] | None = None
    """What the scorer LOOKS AT, overriding the task's own set. ``None`` (default) = the
    task's default: the full probe-entropy set for ade20k, ``INTRINSIC_GROUPS`` (probe-free)
    for in1k/distill. This field used to default to ``INTRINSIC_GROUPS`` and was then
    SILENTLY IGNORED — every task passed its own module constant to ``build_policy`` — so
    the knob existed and did nothing. ``None`` keeps each task's default intact (no run
    changes) while making the override real.

    ``("ln_feat",)`` is the "just the raw canvas" setting: ``ln_feat`` is the canvas spatial
    features with a per-token channel LayerNorm and no other derivation. The remaining
    groups (``cos_prev``/``cos_init``/``feat_delta``/``ent``/``ent_delta``) are the engineered
    ones. The LayerNorm is load-bearing — raw backbone features have std ~186, which is why
    the scorer body uses LayerNorm2d rather than BatchNorm."""

    # Target standardizer + policy optimizer. These are the CanViT-PyTorch-RL canonical
    # values and they apply to a policy group on ANY task (distill / ade20k / in1k) —
    # the scorer's recipe belongs to the scorer, not to whatever task it rides on.
    target_momentum: float = 0.997
    policy_lr: float = 2e-4
    policy_weight_decay: float = 1e-2
    policy_betas: tuple[float, float] = (0.9, 0.95)
    """AdamW betas for the scorer. NOT torch's default: the RL recipe uses beta2=0.95,
    and the harness silently used 0.999 until 2026-07-29 (doc 15 §A, gap #1)."""
    policy_warmup_frac: float = 0.125
    """Fraction of the run spent linearly ramping the scorer's LR, then HOLD
    (``warmup_constant``) — `rl_train.py`'s `warmup_frac`. The harness previously left
    the policy group on ``ScheduleSpec()`` = warmup_steps 0, i.e. no ramp at all
    (doc 15 §A, gap #2). 0.0 disables the ramp.

    Needs a run length to resolve against. ade20k/in1k have ``cfg.max_steps``; DISTILL
    DOES NOT — it is SLURM-array-shaped (``steps_per_job``) and its total is not known at
    config time. On such a task use ``policy_warmup_steps`` instead; ``resolve_spec``
    warns rather than silently ramping over 0 steps."""
    policy_warmup_steps: int = 0
    """Absolute scorer warmup, in steps. Wins over ``policy_warmup_frac`` when > 0. This
    is the escape hatch for tasks with no config-time total (distill). The RL recipe is
    0.125 * 8000 = 1000 steps if you want to set it explicitly."""


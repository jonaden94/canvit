"""Visual-search task config (class-cued search, COCO-Search18 first).

Design: ``canvit_claude/canvit/search/00-design.md``. Haoze's defaults (autoregressive_detection,
branch haoze-wip) unless canvit has a natural equivalent; every formulation choice the
owner named is an option here or in the policy config (``search_policy_config``).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from canvit.core.policy.net import N_UNET_ENC
from canvit.harness.config import FoveatedScaleConfig, JointPolicyConfig


def _default_data_root() -> Path:
    if root := os.environ.get("COCO_SEARCH18_ROOT"):
        return Path(root)
    # All human scanpath datasets live in datasets/human_scanpaths/ since 2026-12-04 (owner); the old path
    # datasets/coco_search18 was a link into the curation folder datasets/visual_search/.
    return Path("/mnt/vast-nhr/projects/nib00021/jonathan/datasets/human_scanpaths/coco_search18")


def _default_wandb_project() -> str | None:
    return os.environ.get("WANDB_PROJECT")


def _default_wandb_entity() -> str | None:
    return os.environ.get("WANDB_ENTITY") or None


def _default_wandb_dir() -> Path | None:
    if d := os.environ.get("WANDB_DIR"):
        return Path(d)
    return None


def _fixed_scale_2() -> FoveatedScaleConfig:
    """exp22/exp32/exp34/exp36 all pretrain the foveated backbone at view scale 2.0."""
    return FoveatedScaleConfig(mode="fixed", fixed_scale=2.0)


@dataclass
class SearchAugConfig:
    """Train-time augmentation (torchvision v2, boxes transformed with the image), applied
    to the original image before letterboxing. Defaults per the design doc §2.3; a ``None`` field takes its
    dataset's default (``resolve_aug``): COCO-Search18 keeps Haoze's, the curated release has its own (owner
    2026-11-27: a 60 % crop zooms in and makes search too easy; colour jitter instead)."""

    hflip_p: float = 0.5
    crop: bool = True
    """Random scaled crop with the image's aspect kept (output = the letterboxed content size)."""
    crop_scale: tuple[float, float] | None = None
    """Kept area fraction (min, max). None: (0.6, 1.0) on coco_search18 (Haoze), (0.9, 1.0) on the release."""
    color_jitter: bool | None = None
    """ColorJitter(*jitter) with p 0.8, then greyscale with p ``grayscale_p``. None: off on coco_search18, on on
    the release."""
    jitter: tuple[float, float, float, float] | None = None
    """(brightness, contrast, saturation, hue) of the jitter. None: Haoze's (0.4, 0.4, 0.4, 0.1) on coco_search18;
    (0.4, 0.4, 0.4, 0.0) on the release, whose prompts can name a colour ("white jug": ~2,000 of 15,335 texts),
    so no hue shift."""
    grayscale_p: float | None = None
    """None: 0.1 on coco_search18 (Haoze), 0.0 on the release (colour prompts)."""
    rotate: bool = False
    """Haoze: rotation +-60 deg, p 0.5 (the box becomes the axis-aligned box of the rotated box)."""
    affine: bool = False
    """Haoze: affine rot +-45 deg, translate +-10 %, scale 0.8-1.2, shear +-15 deg, p 0.5."""
    autocontrast: bool = False
    """Haoze: autocontrast p 0.5."""
    min_box_fraction: float = 1.0
    """A sample is kept only if at least this fraction of the transformed target box lies
    inside the frame; otherwise the geometric chain is redrawn."""
    max_tries: int = 10
    """Redraws before falling back to the un-augmented sample."""


_AUG_DEFAULTS = {
    "coco_search18": dict(crop_scale=(0.6, 1.0), color_jitter=False, jitter=(0.4, 0.4, 0.4, 0.1), grayscale_p=0.1),
    "release": dict(crop_scale=(0.9, 1.0), color_jitter=True, jitter=(0.4, 0.4, 0.4, 0.0), grayscale_p=0.0),
}


def resolve_aug(aug: SearchAugConfig, dataset: str) -> SearchAugConfig:
    """``aug`` with every ``None`` field set to ``dataset``'s default (the fields set by the user are kept)."""
    d = _AUG_DEFAULTS[dataset]
    return replace(aug, **{k: v for k, v in d.items() if getattr(aug, k) is None})


@dataclass
class PromptConfig:
    """Prompt-cued search on the curated release (owner decisions 2026-11-26,
    ``canvit_claude/canvit/search/04-prompt-conditioning-decisions.md``; ``prompt.py``). ``cue='class'`` = the
    class-index path of COCO-Search18 (everything below unused); ``cue='prompt'`` = text and visual prompts, no
    class index anywhere."""

    cue: Literal["class", "prompt"] = "class"
    visual_share: float = 0.5
    """PROPOSAL (not decided by the owner). Share of trials cued by their visual prompt, in [0, 1]: 0 = text only,
    1 = visual only. Trials are dropped only when the epoch cannot meet it (``prompt.assign_prompt_types``); > 0
    needs a release with visual prompts."""
    adaln: bool = True
    """AdaLN of the prompt's 1x1 vector in every backbone block, zero at init."""
    tokens: Literal["none", "1x1", "2x2", "3x3"] = "2x2"
    """PROPOSAL (not decided by the owner). Prompt tokens: none / the 1x1 cell / the 4 cells of 2x2 / the 9 cells
    of 3x3 (empty cells masked); a text prompt is one token. Ordinary tokens of the backbone's local sequence (after
    the registers, no RoPE; self-attention, canvas read and write), added fresh at every glimpse (owner decision
    2026-12-02, ``prompt.py``)."""
    condition_heads: bool = True
    """The task head is FiLM-conditioned on the prompt (else on a zero vector: the backbone alone carries it)."""
    condition_policy: bool = True
    """The policy is FiLM-conditioned on the prompt (else unconditioned)."""
    backbone_lr: float | None = None
    head_lr: float | None = None
    policy_lr: float | None = None
    """Optional separate LRs (backbone; heads incl. the prompt modules; policy). None = ``peak_lr``, the ONE LR of
    all groups by default (decision 6). See the comment in ``SearchRunTask._prompt_spec``."""
    optim_group: Literal["head", "backbone"] | None = None
    """The optimizer group of the prompt modules (``model.prompt``: the AdaLN modulations, the text projection, the
    prompt token's encoder): 'head' = the heads' LR (as exp48); 'backbone' = the backbone's LR, weight decay and
    schedule (needs a trained backbone). None (default since 2026-12-11, audit D5; was 'head') = 'backbone' when the
    backbone trains, else 'head' (every final run's choice); runs recorded before keep theirs
    (``cli.CHANGED_DEFAULTS``). The FiLM ``head_cond`` stays with the heads either way. exp48-ft
    (2026-12-05): the AdaLN at the heads' LR 4e-4 kept ft from learning and grew block 0's input ~3,000x; at the
    backbone's 1e-5 ft learned below frozen's loss (canvit_claude/canvit/search/release_v4/plan.md section 0)."""
    bptt_chunk: int | None = 2
    """Decided (Jonathan 2026-12-04: 2 in both exp48 arms). The backbone trains through the rollout in chunks of this many glimpses (truncated
    BPTT, as distill); None = one graph over all ``n_timesteps`` glimpses (did not fit a V100-32GB at batch 16 with
    10 glimpses). A frozen backbone without AdaLN and prompt tokens keeps the chunks too (``SearchRunTask.bptt_for``):
    then they only free the head and policy graphs."""
    train_timesteps: int | None = None
    """Glimpses per TRAINING episode (validation keeps ``n_timesteps``; owner 2026-11-26). None = a random length per
    batch, canvit's distill paradigm unchanged: chunks of 2 glimpses, after each chunk continue with probability
    ``train_length_continue`` (P(n = 2k) = 0.5^k at 0.5, mean 4, no cap), seeded by (``seed``, step) so a resume
    draws the same lengths (``SearchRunTask._train_length``); frozen runs draw the same. An int = that fixed length."""
    train_length_continue: float = 0.5
    """The random training length's continue probability (distill's ``continue_prob``)."""
    distill_weight: float = 0.0
    """Weight of the distillation loss (DINOv3 scene features from the canvas, as in pretraining) next to the
    search loss. 0 = off: no teacher is built or called."""
    cosine_map: bool = False
    """The zero-shot cosine map inside the model (row 15 plan B, Jonathan 2026-12-08): c = cos(DINOv3 features the
    pretraining scene head predicts from the CURRENT canvas, the prompt's raw vector) [B, G, G]. Heatmap logits =
    head + w_h * c; presence logit = head + w_p * max(c) + b_p (one (w_h, w_p, b_p) per prompt type); the policy reads c as one more input channel (its
    group gate starts at 0). The head's output conv and presence Linear start at zero, so step 0 = the training-free
    baseline's map. Keeps the scene head (trainable; ``scene_optim_group``). FiLM heads (unet / linear) only."""
    cosine_init: tuple[float, float, float, float, float, float] = (17.9, 12.47, -2.65, 18.0, 10.0, -3.57)
    """(w_h, w_p, b_p) for text cues, then for picture cues, at init with ``cosine_map`` (one learned set per prompt
    type: the two cue types give cosines on different scales, mean max(c) 0.23 text vs 0.56 picture). Text: the
    temperature that fits the training heatmaps with the map alone, and the logistic fit of presence on max(c),
    measured on basic-v5 TRAINING trials with frozen exp38 step-442368 (row 15 record,
    ``canvit_claude/canvit/search/zeroshot_improve/cosine_init_fit.json``). Picture: for the CENTRED map (the default
    ``cosine_centre``; every final run, canvit a7d6aef): w_h 18 and w_p 10 from the row 17 sweep, b_p refitted with
    w_p fixed (``canvit_claude/canvit/search/zeroshot_improve/picture_drop/README.md`` 'Picture cosine init sweep').
    Default before 2026-12-11 (audit D3): picture (12.96, 7.66, -4.42), the fit on the plain map; with
    ``cosine_centre none`` pass that (training refuses the mismatched pairs, ``SearchCmd.check``)."""
    policy_residual: tuple[float, float] | None = None
    """Residual policy (row 15 exp51b, Jonathan 2026-12-08): the policy's logits = its scorer's + w_pi * c (c = the
    cosine map above, on the current canvas), softmax, sample (training) / argmax (eval); no inhibition of return.
    (w_pi text, w_pi picture), one per prompt type, FIXED (not learned); the scorer's output conv starts at zero, so
    the policy starts as softmax(w_pi * c) and learns the residual. Needs ``cosine_map`` and ``--rl.objective pg``.
    None (default) = off, byte-identical."""
    policy_residual_learn: bool = False
    """Row 15 exp51c (Jonathan 2026-12-08): w_pi LEARNED, as log w_pi per prompt type (a parameter on the policy's
    scorer, so policy optimizer group, LR, clipping, checkpoint), initialised at log ``policy_residual``. Off
    (default): w_pi fixed."""
    scene_optim_group: Literal["head", "backbone"] | None = None
    """The optimizer group of the kept scene head (norm + proj; its standardizer is a buffer): 'head' = the heads'
    LR (as before), 'backbone' = the backbone's (it is pretrained, and the cosine map's zero-shot quality rests on
    it). None (default since 2026-12-11, audit D5; was 'head') = as ``optim_group``: 'backbone' when the backbone
    trains, else 'head'."""
    best_prompt_type: Literal["mean", "text", "visual"] = "mean"
    """Which prompt type's mean found rate selects the best checkpoint (open for the owner)."""
    v100_math_sdpa: bool = False
    """Allow gradients through the backbone on a V100 (sm_70) by switching SDPA to its math kernel for the run.
    Without it such a run is refused (``task.sdpa_guard``): there the memory-efficient SDPA backward returns
    garbage gradients (~1e12 at block 0; CPU and math-only give ~10, 2026-11-26). Applies to every search run
    (class-cued with a trained backbone too), not only prompt-cued ones."""
    readout_layers: int = 2
    """``--cfg.head xattn``: decoder layers (self-attn among the prompt queries, cross-attn to the canvas, MLP)."""
    readout_heads: int = 8
    """``--cfg.head xattn``: attention heads per layer."""
    eval_cosine_baseline: bool = False
    """Also report the zero-shot baseline: heatmap = cosine of the canvas's predicted DINOv3 patch features and the
    raw prompt vector (needs the pretraining scene head, kept for it). A checkpoint trained without it (a frozen
    backbone, e.g. exp48-frozen) gets it from ``--cfg.model-repo`` at evaluation, only if its CanViT weights equal
    that source's. Adds ``found_cos*``, ``presence_auc_cos`` / ``presence_auc`` and the rule ``greedy_cos``."""
    cosine_centre: Literal["none", "visual", "all"] = "visual"
    """Row 17 (canvit_manager 2026-12-08; training with it: Jonathan 2026-12-09, exp51e). The cosine map (the
    training-free baseline's, ``eval_cosine_baseline``, and the model's own, ``cosine_map``, incl. the policy's
    channel) taken orthogonal to the mean DINOv3 patch direction m (the scene standardizer's mean over positions,
    normalised): cos(P s, P r), P = I - m m^T, for the rows of the chosen prompt types ('visual': picture cues only;
    'all': every row). Reason: average picture cues point along m (cos .73, pairwise .69 between COCO-Search18
    categories; text .12), so the plain picture map mostly scores how typical a patch is. 'none': the
    plain cosine. 'visual' is the default since 2026-12-11 (audit D3, Jonathan: the training-free baseline with
    picture cues is defined centred, 2026-12-09); before it was 'none', and a run that recorded 'none' or predates
    the field keeps 'none' when evaluated or resumed (``cli.CHANGED_DEFAULTS``). With ``eval_cosine_baseline`` and
    'visual': the "training-free baseline (average picture cue, centred)". Applies in training too (the model's
    map, its heads' and policy's input); it is part of the run's config, so a checkpoint trained with it is evaluated
    with it; on a checkpoint trained without it the flag changes the map at evaluation only. With ``cosine_map`` in
    training, the picture entries of ``cosine_init`` must fit the map (the centred cosines are on another scale):
    training refuses a centred map with the plain map's default picture init and the reverse (``SearchCmd.check``)."""
    eval_single_visual_cue: bool = False
    """Evaluation only (needs visual prompts: a visual share > 0, or ``--cfg.visual-prompts``). Default (since
    2026-12-08, Jonathan): a visual row's prompt is its class's average picture cue (``release.PrototypePrompts``):
    per cell (1x1, 2x2, 3x3) the mean of the L2-normalised cell over the class's boxes, L2-normalised again.
    Release val: all ``vp_candidates`` boxes of the trial's prompt that are not on a val picture or a near-duplicate
    of one; COCO-Search18: all ``vp_test`` boxes of the category. This flag: one other instance's picture per trial
    instead (release val: ``val.parquet``'s fixed ``vp_idx``; COCO-Search18: ``release.coco_test_prompts``), the only
    val cue before 2026-12-08, so val numbers of runs from before then are single-cue. With
    ``eval_cosine_baseline``: the default = the training-free baseline (average picture cue), this flag = the
    training-free baseline (picture cue)."""


@dataclass
class SearchConfig:
    # --- data ------------------------------------------------------------------
    dataset: Literal["coco_search18", "release"] = "coco_search18"
    """``coco_search18``: the class-cued COCO-Search18 path (``data_root``, ``split``, ``condition``).
    ``release``: a curated search release of get_datasets (``release_dir``; ``release.py``): text-cued
    trials, half of them target-absent; its training order is fixed by (``seed``, epoch, position)."""
    release_dir: Path = Path("/user/henrich1/u25995/jonathan/datasets/visual_search/search_release/basic-v6")
    """``dataset='release'``: the release folder (its ``README.md`` is the spec). A new release = a new folder.
    Default basic-v6 since 2026-12-14 (Jonathan, row 34; basic-v5 before): runs recorded before keep basic-v5 when
    rebuilt or resumed (``cli.CHANGED_DEFAULTS``)."""
    visual_prompts: bool = False
    """Samples also carry the trial's visual prompt (``vp_feat`` [14, 768], ``vp_cov`` [14], ``vp_valid``; spec
    section 7 of a release with visual prompts, read from ``release_dir``). ``release``: the sampler's / val's
    ``vp_idx``. ``coco_search18``: evaluation only, a fixed prompt per trial from ``release_dir``'s ``vp_test``
    (training on COCO-Search18 with it is refused). Off: samples exactly as without visual prompts."""
    prompt: PromptConfig = field(default_factory=PromptConfig)
    data_root: Path = field(default_factory=_default_data_root)
    """COCO-Search18 root in the restructured layout: ``images/<name>.jpg`` (flat) +
    ``fixations/*.json`` (``data.py``). The padded release (Haoze's setting), not ``_nopadding``."""
    split: Literal[1, 2] = 1
    """The dataset's ``split1`` (the paper's) or ``split2`` train/valid assignment."""
    condition: Literal["tp", "both"] = "both"
    """``both`` (Haoze's default): every target-present AND every target-absent (image, cue)
    pair, about 50/50; adds the presence readout and its loss. ``tp``: target-present only.
    All images live in ``data_root/images/`` (the restructured layout, see ``data.py``)."""
    coco_drop_valid_pictures: bool = False
    """Class-cued TRAINING on COCO-Search18 (row 23, 2026-12-10): leave out every train pair whose picture is also a
    valid picture (split1: 21 pairs on 20 pictures). Off: the split's train pairs as before."""
    class_random_train_length: bool = False
    """Class-cued TRAINING (row 23, 2026-12-10): each step's glimpse count drawn as prompt-cued search draws it
    (``prompt.train_timesteps`` / ``prompt.train_length_continue``, ``SearchRunTask._train_length``; validation keeps
    ``n_timesteps``), with ``prompt.bptt_chunk`` chunks (the frozen prompt-cued runs' regime), so a class-cued run
    trains like run 8. Off: every step ``n_timesteps`` glimpses, no BPTT (as before). Prompt-cued search always draws."""
    coco_part: Literal["valid", "trainval", "select", "extended"] = "valid"
    """Evaluation on COCO-Search18 only (``harness.evaluate``): the pairs to evaluate. ``valid``: the split's valid
    pairs (training-time validation reads these). ``trainval``: train + valid pairs, the zero-shot test of a model
    that never trained on COCO-Search18 (the curated release holds out all its pictures). ``select`` / ``extended``
    (row 33, Jonathan 2026-12-14; split1 only): split1 train's selection set (checkpoint + presence threshold are
    chosen on it, nothing is reported from it) and the extended test (the rest of split1 train), both without the
    pictures that are also valid pictures (``cs18_sets.py``, file ``cs18_sets_split1.json``). Training refuses all
    but ``valid``."""
    coco_text: dict[str, str] = field(default_factory=dict)
    """Evaluation on COCO-Search18 only: the text prompt of these categories instead of the category name, e.g.
    ``--cfg.coco-text mouse "computer mouse"``. Keys must be COCO-Search18 categories. Empty = the names."""
    scene_size: int = 512
    """Square scene side in px; the 1680x1050 images are letterboxed into it."""
    aug: SearchAugConfig = field(default_factory=SearchAugConfig)

    # --- model -----------------------------------------------------------------
    model_repo: str | None = None
    """The pretrained FOVEATED CanViT: an HF repo id, a local HF dir or a training ``.pt``.
    Required (there is no published foveated search backbone to default to)."""
    retina: str | None = None
    """A MULTI-RETINA backbone is used through this one retina, by name as the backbone's patcher
    lists it (e.g. ``cmf0.75_res65_cps6``), or through ALL of them with ``all`` (as distill
    trains: each training sample draws its retina, held for its glimpses; validation runs every
    retina on the same images and reports the mean under the usual keys, so the best checkpoint
    follows the mean, plus each retina's metrics under ``<retina>/``). Required for such a
    backbone, refused for a single-retina one."""
    canvas_grid: int | None = None
    """None = scene_size // patch_size (32 for ViT-B/16 at 512 px)."""
    foveated_scale: FoveatedScaleConfig = field(default_factory=_fixed_scale_2)
    """Must match the backbone's pretraining view scale, or every glimpse is out of distribution."""
    head: Literal["unet", "linear", "xattn"] = "unet"
    """``unet`` / ``linear``: the FiLM-conditioned conv head (``head.SearchHead``). ``xattn`` (prompt-cued only): the
    cross-attention readout ``head.PromptQueryHead``, the prompt as the query of a small decoder over the canvas
    tokens (``prompt.readout_layers`` / ``readout_heads``)."""
    head_width: int | None = None
    """None = 64 (unet / linear) or 256 (xattn)."""
    head_block_layers: int = 2
    head_levels: int = N_UNET_ENC
    """Depth of the head's U-Net (resolutions; 6 pools 32x32 down to 1x1, 3 stops at 8x8) --
    the head's counterpart of ``--cfg.rl.policy-levels``. ``unet`` head only."""
    cond_dim: int = 64
    """Width of the target-class embedding(s) (Haoze: 64)."""
    embedding: Literal["separate", "shared"] = "separate"
    """``separate``: the task head and the policy each learn their own class embedding.
    ``shared``: one embedding (in the head) read by both, each with its own FiLM projections."""
    detach_policy_embedding: bool = False
    """``shared`` only: the policy reads a detached copy, so only the task loss trains it."""
    dropout: float = 0.0
    """Dropout2d before the head's output conv. Off by default."""
    presence_readout: Literal["mean", "top_cos", "top_nocos"] = "mean"
    """What the learned presence Linear reads (FiLM heads). ``mean``: the head's last feature map averaged over all
    cells (Haoze; can use scene context). ``top_cos`` / ``top_nocos`` (row 27 exp52c, Jonathan 2026-12-11): that
    map at ONE cell, the argmax of the final heatmap logits (with ``cosine_map``: head + w_h * c), no gradient
    through the choice. ``top_cos``: presence = Linear(h_top) + w_p * c_top + b_p (needs ``cosine_map``; replaces
    w_p * max c); ``top_nocos``: presence = Linear(h_top) only, the cosine map still enters the heatmap."""

    # --- loss --------------------------------------------------------------------
    loss: Literal["kl_gaussian", "nll_point"] = "kl_gaussian"
    """``kl_gaussian`` (Haoze): KL(target || softmax over the canvas grid), target = a
    normalised Gaussian per box centre. ``nll_point``: cross-entropy on the cell holding the
    box centre (the sigma -> 0 limit; Tom's comparison)."""
    target_sigma: float = 2.5 / 64
    """Gaussian sigma as a fraction of the scene side (Haoze: 2.5 cells on a 64x64 heatmap)."""
    supervise: Literal["last", "every"] = "last"
    """``last`` (Haoze): only the last glimpse's loss trains the head. ``every``: all glimpses.
    Applies to the heatmap loss AND the presence loss (Haoze: both last)."""
    presence_loss: Literal["focal", "ce"] = "focal"
    """``condition='both'`` only. Loss of the present/absent readout: Haoze's focal loss
    (gamma ``presence_focal_gamma``) or plain binary cross-entropy."""
    presence_focal_gamma: float = 2.0
    presence_weight: float = 0.75
    """Weight of the presence loss. 0.75 reproduces Haoze's focal alpha 0.75, which in his
    implementation scales every sample alike (it is not class balancing)."""

    # --- rollout / eval ----------------------------------------------------------------
    n_timesteps: int | None = None
    """Glimpses per episode: the centred t0 fixation plus n-1 chosen ones. None = 4 (Haoze) for
    ``prompt.cue='class'``, 10 for ``'prompt'`` (the metric of record averages t1..t9). Prompt-cued search trains
    with its own length (``prompt.train_timesteps``); validation always runs this many."""
    eval_policies: tuple[str, ...] | None = None
    """Fixation policies run at every validation. ``random``: seeded random fixations.
    ``greedy``: the argmax of the current task heatmap, never revisiting a cell.
    ``policy``: the learned scorer's argmax (skipped when no policy is trained).
    ``greedy_cos`` (prompt-cued, needs ``--cfg.prompt.eval-cosine-baseline``): the argmax of the zero-shot cosine
    map, never revisiting a cell; with the cosine guess, a training-free active baseline.
    ``greedy_cos_revisit``: the same, but any cell may be fixated again (the canvas update moves the max).
    None = all three for ``prompt.cue='class'``; ``('policy',)`` for ``'prompt'`` (a full release validation per
    rule takes long; owner 2026-11-26: no automatic random passes, list a baseline rule or run ``harness.evaluate``)."""
    overlap_box_frac: float = 0.1
    """Side of the square drawn around a point, as a fraction of the scene side, for the
    lenient metrics ``found_X_percent`` (the task head's argmax) and ``hit_X_percent`` (the
    fixations): a success if the square overlaps the target box. X follows this value
    (0.1 -> ``found_10_percent``). 0.1 = GVSM's fixation box / Haoze (64 px at 640). The
    strict ``found`` / ``hit`` (point inside the box) do not depend on it."""
    eval_seed: int = 1234
    limit_val_batches: int | None = None
    eval_cs18: bool = True
    """Prompt-cued search on the release (``dataset='release'``, ``prompt.cue='prompt'``) with a learned policy:
    every validation also runs the COCO-Search18 zero-shot test (``split``'s valid pairs from ``data_root``, the
    loader of ``harness.evaluate --cfg.dataset coco_search18``) after the release val, with the learned policy only
    and the same prompt types (text = the category name, visual = the category's prompt from the release's
    ``vp_test``). Keys ``cs18/<key>`` (with ``--cfg.retina all`` also ``cs18/<retina>/<key>``); never part of
    ``best_metric``. Seeded like the release val, so training is unchanged. Off: ``--cfg.no-eval-cs18``; no effect
    in other modes."""
    presence_threshold: dict[str, float] = field(default_factory=dict)
    """Evaluation (row 33): a presence threshold per cue type (keys ``text``, ``visual``, ``class``; the cosine
    baseline's score ``text_cos`` / ``visual_cos``), e.g. the one chosen on the selection set; adds
    ``presence_acc_thr[_cos]_t<T-1>_<policy>`` (accuracy of "present iff score > threshold"; the head's score is
    its logit). Every eval also logs ``presence_thr[_cos]`` / ``presence_acc_best[_cos]`` (best-accuracy threshold
    and its accuracy). Empty: nothing added."""
    cs18_val_part: Literal["valid", "select"] = "select"
    """``eval_cs18``'s pairs (row 33, Jonathan 2026-12-14). ``valid``: split1 valid, keys ``cs18/`` (the default
    before row 35; runs recorded before keep it, ``cli.CHANGED_DEFAULTS``). ``select`` (default since row 35): the
    selection set (``coco_part`` select), keys ``cs18sel/``, so the tests (valid, extended) are scored only on final
    checkpoints; it also keeps the zero-shot checkpoints ``select*.pt`` (``SearchRunTask.select_metrics``)."""
    best_criterion: Literal["found_cell_last", "found_cell_mean"] = "found_cell_last"
    """What ``best.pt`` (the in-domain checkpoint, release val) maximises (row 35, Jonathan 2026-12-14):
    ``found_cell_last`` = found_cell at the last glimpse (t9), mean over the prompt types; ``found_cell_mean`` = the
    mean of found_cell over t1..t(T-1) (the default before row 35; runs recorded before keep it). Both under the
    learned policy (random fixations without one) and ``prompt.best_prompt_type``."""

    # --- optimisation -----------------------------------------------------------------
    batch_size: int = 16
    eval_batch_size: int = 32
    num_workers: int = 4
    peak_lr: float | None = None
    """Task head (Haoze: AdamW lr 1e-4). None = by cue (audit D6, 2026-12-11; ``PROMPT_RECIPE``): class 1e-4 (Haoze),
    prompt 4e-4 (the recipe every prompt-cued run since exp43 passes; before 2026-12-11 the default was 1e-4 for
    both, and runs recorded before keep theirs, ``cli.CHANGED_DEFAULTS``)."""
    weight_decay: float | None = None
    """Task head (Haoze's search config: 0.01; his 0.05 is the COCO-pretraining config's). None = by cue: class 0.01,
    prompt 1e-4 (audit D6)."""
    warmup_steps: int | None = None
    """None = by cue: class 500, prompt 0 (audit D6)."""
    lr_schedule: Literal["cosine", "constant"] | None = None
    """Task head LR after the warmup: ``cosine`` (Haoze) decays to 0 at ``max_steps``;
    ``constant`` holds ``peak_lr`` (the policy's schedule). None = by cue: class cosine, prompt constant (audit D6)."""
    max_steps: int = 20000
    grad_clip: float = 1.0

    # --- run identity / logging (same trio as every task) ------------------------------
    run_group: str | None = None
    run_name: str | None = None
    logs_dir: Path = Path("logs")
    log_every: int = 20
    val_every: int = 500
    viz_every: int = 500
    """Figures (``viz.py``) of a training rollout every N steps, and of the first val batch
    under each eval policy at validations that fall on a multiple of N. 0 = off."""
    viz_samples: int = 6
    """Samples per figure: half target-present (top row of blocks), half target-absent."""
    device: str = "cuda"
    amp: bool = True
    seed: int = 0
    resume_from: Path | None = None
    """Continue ANOTHER run's checkpoint with its full state (RunSettings.resume_from): weights,
    AdamW, policy (incl. reward normalisers and entropy coefficient), step count; the LRs are
    this config's (e.g. an LR decay of a finished run). Only used while this run has no
    checkpoint of its own."""
    seed_ckpt: Path | None = None
    """Start from the WEIGHTS of another search run's checkpoint (RunSettings.seed_ckpt): model and policy (incl.
    its reward normalisers and entropy coefficient), fresh AdamW, step 0. Unlike ``resume_from`` the optimizer groups
    may differ, e.g. a run that trains only the policy of an earlier joint run (``--spec.train-head False``)."""
    init_policy_gaze: Path | None = None
    """Start the policy's scorer from the head of this ``gaze`` checkpoint (``task.load_gaze_head``): a head built like
    the policy (same width / block_layers / levels, history, FiLM of width ``cond_dim``, no centre-bias term), trained
    with a zero cue. The policy's cue input (``prompt_cond``) starts at zero and the cosine map's gate at 0, so at
    step 0 the policy computes the gaze head. Needs ``--rl.history``; a fresh run only (a resume loads its own)."""
    freeze_policy_cue: bool = False
    """Probe (row 51): the policy's cue inputs get zero gradients, so they stay at their start: ``prompt_cond`` (zero
    after ``init_policy_gaze``) and the cosine map's gate entry (0). Prompt-cued search only."""
    policy_kl_gaze: float = 0.0
    """Row 51: weight beta of ``KL(pi_gaze || pi)`` added to the policy loss at every policy glimpse, pi_gaze = a frozen
    copy of the policy right after ``init_policy_gaze`` (the gaze head; cue 0, map gate 0) scoring the same input.
    0 (default): off. Needs ``init_policy_gaze``."""
    tracker: Literal["comet", "wandb", "none"] = "wandb"
    wandb_project: str | None = field(default_factory=_default_wandb_project)
    wandb_entity: str | None = field(default_factory=_default_wandb_entity)
    wandb_dir: Path | None = field(default_factory=_default_wandb_dir)

    def __post_init__(self) -> None:
        prompt = self.prompt.cue == "prompt"
        for name, value in (PROMPT_RECIPE if prompt else CLASS_RECIPE).items():
            if getattr(self, name) is None:
                setattr(self, name, value)
        if self.head_width is None:
            self.head_width = 256 if self.head == "xattn" else 64
        if self.n_timesteps is None:
            self.n_timesteps = 10 if prompt else 4
        t = self.prompt.train_timesteps
        if prompt and t is not None and t < 1:
            raise ValueError(f"--cfg.prompt.train-timesteps {t} must be >= 1")
        if self.eval_policies is None:
            self.eval_policies = ("policy",) if prompt else ("random", "greedy", "policy")
        if self.prompt.cosine_map and not prompt:
            raise ValueError("--cfg.prompt.cosine-map needs --cfg.prompt.cue prompt (the prompt's raw vector)")
        if self.prompt.policy_residual is not None and not self.prompt.cosine_map:
            raise ValueError("--cfg.prompt.policy-residual adds w_pi * the cosine map to the policy: it needs "
                             "--cfg.prompt.cosine-map")
        if self.prompt.policy_residual_learn and self.prompt.policy_residual is None:
            raise ValueError("--cfg.prompt.policy-residual-learn learns w_pi of --cfg.prompt.policy-residual: set its init")
        if self.prompt.cosine_map and self.head == "xattn":
            raise ValueError("--cfg.prompt.cosine-map adds to the FiLM head's logits (unet / linear), not xattn")
        if {"greedy_cos", "greedy_cos_revisit"} & set(self.eval_policies) and not (prompt and self.prompt.eval_cosine_baseline):
            raise ValueError("--cfg.eval-policies greedy_cos follows the zero-shot cosine map: it needs "
                             "--cfg.prompt.cue prompt and --cfg.prompt.eval-cosine-baseline")
        if self.prompt.eval_single_visual_cue and not (self.prompt.visual_share > 0 if prompt else self.visual_prompts):
            raise ValueError("--cfg.prompt.eval-single-visual-cue chooses the visual prompts: it needs them "
                             "(--cfg.prompt.cue prompt with --cfg.prompt.visual-share > 0, or --cfg.visual-prompts)")


# The optimisation defaults per cue (audit D6, Jonathan 2026-12-11: prompt-cued defaults = the recipe every
# prompt-cued run passes, launcher slurm/runs/exp51_cosine_map/exp51.sh; class-cued keeps Haoze's). Not changed by
# D6 although the recipe passes other values: the policy's weight decay / warmup / entropy target, head and policy
# sizes, supervise, batch size (left to the launcher).
CLASS_RECIPE = {"peak_lr": 1e-4, "weight_decay": 0.01, "warmup_steps": 500, "lr_schedule": "cosine"}
PROMPT_RECIPE = {"peak_lr": 4e-4, "weight_decay": 1e-4, "warmup_steps": 0, "lr_schedule": "constant"}
CLASS_REWARD = {"reward": "terminal", "reward_center": "batch_mean", "reward_scale": "batch_std"}
PROMPT_REWARD = {"reward": "fractional", "reward_center": "running_mean", "reward_scale": "running_std"}


def resolve_search_rl(rl: JointPolicyConfig, *, prompt: bool) -> JointPolicyConfig:
    """The search policy's reward fields left at 'default' (``search_policy_config``), resolved by cue (audit D6):
    class-cued Haoze's terminal reward with FoAViS's per-step batch standardisation, prompt-cued exp43's fractional
    reward with running standardisation. 'default' therefore means this in search, not the generic per-objective
    default (``harness.policy.rl.resolve_reward``)."""
    table = PROMPT_REWARD if prompt else CLASS_REWARD
    return replace(rl, **{k: v for k, v in table.items() if getattr(rl, k) == "default"})


# FoAViS's entropy target was 3.5 nats on a 64x64 policy grid. The same spatial spread on
# the 32x32 grid is 3.5 - ln(4096/1024) = 3.5 - ln 4 ~ 2.11 nats (e^H ~ 8.3 effective cells,
# ~0.8 % of the image, as in FoAViS).
SEARCH_ENTROPY_TARGET = 3.5 - math.log(4.0)


def search_policy_config() -> JointPolicyConfig:
    """The search task's policy defaults (design doc §5): PG on the plain canvas, a 32x32
    fixation grid, the reward by cue (``resolve_search_rl``: class-cued Haoze's terminal reward with FoAViS's
    per-step batch standardisation, prompt-cued exp43's fractional one with running standardisation) and
    no learned baseline, FoAViS's entropy target and dual step adapted to 32x32, and a
    scorer as small as the task head (64 wide, 2 blocks per stage)."""
    return JointPolicyConfig(
        objective="pg",
        select_bn_eval=False,  # the search scorer has no BatchNorm; keep it explicit
        feature_groups=("ln_feat",),
        centers_per_axis=32,
        width=64,
        block_layers=2,
        reward="default",  # by cue: resolve_search_rl (audit D6; was terminal / batch_mean / batch_std for both)
        reward_center="default",
        reward_scale="default",
        entropy_target=SEARCH_ENTROPY_TARGET,
        alpha_lr=0.01,
        entropy_alpha_init=1e-3,
        entropy_alpha_min=1e-6,
        entropy_alpha_max=0.1,
        entropy_update="per_rollout",
        # Saccade cost off (the default). Stage 1 (fixed beta): --rl.saccade-cost log
        # [--rl.saccade-cost-r R] --rl.saccade-cost-weight {0,0.1,0.3,1.0} (combine 'standardized').
        # Stage 2 (one beta-conditioned policy): --rl.saccade-cost-beta-mode conditioned
        # --rl.saccade-cost-weight 1.0 (beta ~ U[0, 1]) [--rl.saccade-cost-beta-eval 0.3].
        saccade_cost="none",
    )

"""The ``gaze`` task's config: a fixation policy trained on human scanpaths (docs/gaze.md)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from canvit.harness.config import FoveatedScaleConfig

POOL = Path("/mnt/vast-nhr/projects/nib00021/jonathan/datasets/human_scanpaths/gaze_pool_v1")


@dataclass
class GazeConfig:
    """One scanpath = one sample. After the glimpses at fixations 0..t-1 the policy predicts the 32x32 cell of fixation
    t; the loss is the cross-entropy, averaged over the fixations of the batch."""

    model_repo: str | None = None
    """The pretrained foveated CanViT (a training ``.pt``). Required for a fresh run."""
    retina: str | None = "cmf0.75_res65_cps6"
    """The one retina of a multi-retina backbone that is used, or ``mixed``: one drawn per scanpath in training (as in
    the backbone's pretraining), each retina scored on its own in ``evaluate`` (``task.use_retina``)."""
    foveated_scale: FoveatedScaleConfig = field(
        default_factory=lambda: FoveatedScaleConfig(mode="fixed", fixed_scale=2.0))
    """Must match the backbone's pretraining view scale."""
    scene_size: int = 512

    # --- data
    pool: Path = POOL
    """The pool folder (``canvit.gaze.pool``): one pysaliency folder per set, with split / picture attributes."""
    sets: tuple[str, ...] = ("AVS", "WILMING")
    """Trained on and validated on (each set on its own). Any folder of ``pool``."""
    train_splits: tuple[Literal["train", "val", "test"], ...] = ("train",)
    """Trained on the scanpaths of these splits (e.g. ``train test``: every picture but the validation block's, for a
    final model). The centre bias stays the training split's."""
    train_fraction: float = 1.0
    """Train on this share of the training PICTURES (fixed, nested subsets; the same share of every stratum)."""
    eval_split: Literal["train", "val", "test"] = "val"
    """The split ``evaluate`` scores. Test pictures only once, at the end."""
    max_fixations: int = 10
    """Use fixations 0..max_fixations-1; 0 is input only, so the rest are predicted."""
    start: Literal["fixation", "centre"] = "fixation"
    """Where glimpse 0 lands: the person's fixation 0, or the picture centre (as the search / distill rollouts do)."""
    mirror: bool = False
    """Training only: each epoch shows every training scanpath left-right mirrored with probability 1/2 (scene image,
    fixations, glimpse places, target cells and the per-cell tables together); the coins depend on (seed, epoch) only."""

    # --- what the policy sees
    features: Literal["canvas", "dinov3"] = "canvas"
    """``canvas``: CanViT's canvas after the glimpses. ``dinov3``: patch features of the whole sharp picture."""
    glimpses: Literal["own", "other_picture", "start", "none"] = "own"
    """``own``: glimpses at the person's fixations. ``other_picture``: glimpse 0 at the person's, the later ones where
    someone looked on ANOTHER picture of the same set. ``start``: glimpse 0 only. ``none``: the blank canvas."""
    history: bool = True
    """Past-fixation input (``model.history_maps``): distance, dx, dy of the last 4, all past positions, the index."""
    history_last_only: bool = False
    """History maps from the last 4 fixations only (DeepGaze III's history). The canvas still holds every glimpse
    unless ``features`` is ``dinov3``."""

    # --- the policy (exp42's scorer)
    width: int = 128
    block_layers: int = 3
    levels: int = 3
    film_cond_dim: int | None = None
    """The scorer also gets a search policy's FiLM layers (this cue width; run 7: 64), fed a zero cue: a head to start a
    search policy from (``search`` ``--cfg.init-policy-gaze``). None: no FiLM."""
    centre_bias_term: bool = True
    """Add ``w * log centre bias`` to the scores (w learned, 1 at the start). False: no such term (w fixed at 0)."""
    init_policy: Path | None = None
    """Start the scorer's INNER layers from the policy in this checkpoint (its ``policy_state``). The output layer, the
    history input and the centre bias's weight start as in a fresh head of the same seed."""
    init_policy_full: bool = False
    """With ``init_policy``: take EVERY scorer weight (inner layers, history input, output layer), from a policy built
    like this head (``JointPolicyConfig.history``, same width / block_layers / levels); the centre bias's weight starts
    at 1 as in a fresh head."""
    init_policy_scale: float = 1.0
    """Fixed factor on that scorer's output, stored in the checkpoint: fresh / loaded size of the features before the
    output layer, so that the same learning rate moves the scores as much as in a fresh head."""
    seed_ckpt: Path | None = None
    """Start from the WEIGHTS of another gaze run (backbone + policy), fresh optimizer (RunSettings.seed_ckpt)."""

    # --- optimisation
    peak_lr: float = 1e-4
    backbone_lr: float = 0.0
    """0: the backbone is frozen. > 0: it is tuned too, at this learning rate (same schedule)."""
    weight_decay: float = 1e-2
    warmup_steps: int = 200
    max_steps: int = 8000
    bptt_chunk_size: int = 2
    """Tuned backbone only: backpropagate through this many glimpses at a time, as in pretraining."""
    batch_size: int = 32
    eval_batch_size: int = 64
    num_workers: int = 8
    grad_clip: float = 1.0
    val_every: int = 500
    log_every: int = 20
    save_scores: Path | None = None
    """``evaluate`` also writes every scored fixation to this ``.npz`` (``task.evaluate``)."""
    save_maps: bool = False
    """With ``save_scores``: also every scored fixation's predicted log probability of each of the G*G cells (``map``,
    float16 [fixations, G*G]), e.g. to score in pixels afterwards."""

    # --- run
    device: str = "cuda"
    amp: bool = True
    seed: int = 0
    run_group: str | None = None
    run_name: str | None = None
    logs_dir: Path = Path("logs")
    tracker: Literal["comet", "wandb", "none"] = "wandb"
    wandb_project: str | None = field(default_factory=lambda: os.environ.get("WANDB_PROJECT"))
    wandb_entity: str | None = field(default_factory=lambda: os.environ.get("WANDB_ENTITY") or None)
    wandb_dir: Path | None = field(
        default_factory=lambda: Path(os.environ["WANDB_DIR"]) if os.environ.get("WANDB_DIR") else None)

    @property
    def n_timesteps(self) -> int:
        """Glimpses per rollout = predicted fixations (the harness reads the BPTT horizon here)."""
        return self.max_fixations - 1

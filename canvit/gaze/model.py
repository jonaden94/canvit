"""CanViT + the gaze policy (its head), and the policy's fixation-history input."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from canvit.core.backbone import BackboneName, create_backbone
from canvit.core.model.base.config import rebuild_canvit_config, serialize_canvit_config
from canvit.core.model.base.impl import CanViT
from canvit.core.model_source import load_pretraining
from canvit.core.policy.features import POLICY_GRID, efference_copy_map
from canvit.core.policy.net import ViewpointScorer

log = logging.getLogger(__name__)

LAST = 4
HISTORY_CHANNELS = 3 * LAST + 2
PRETRAINING_ONLY_PREFIXES = ("scene_cls_head.", "scene_patches_head.", "cls_standardizers.", "scene_standardizers.")


def history_maps(past: Tensor, grid: int = POLICY_GRID) -> Tensor:
    """[B, t, 2] past fixations (scene (x, y), oldest first) -> [B, HISTORY_CHANNELS, grid, grid]: for each of the last
    LAST, newest first, every cell's distance, dx, dy to it (0 everywhere if there is none); a Gaussian bump (one cell
    wide) at EVERY past fixation, summed; and the number of past fixations / 10."""
    B, t, _ = past.shape
    c = (torch.arange(grid, device=past.device, dtype=torch.float32) + 0.5) * (2.0 / grid) - 1.0
    cells = torch.stack([c.expand(grid, grid), c[:, None].expand(grid, grid)])  # (x, y) of each cell
    d = cells[None, None] - past.flip(1)[:, :LAST, :, None, None]  # [B, <= LAST, 2, grid, grid]
    rel = torch.cat([d.norm(dim=2, keepdim=True), d], 2).flatten(1, 2)
    rel = F.pad(rel, (0, 0, 0, 0, 0, 3 * LAST - rel.shape[1]))
    seen = efference_copy_map(past.flip(-1).reshape(B * t, 2), grid, 2.0 / grid).reshape(B, t, grid, grid).sum(1, True)
    return torch.cat([rel, seen, torch.full_like(seen, t / 10)], 1)


class GazeHead(nn.Module):
    """Scores [B, G*G] = score_scale * scorer(features, history) + w * log centre bias (w learned, 1 at the start).

    ``score_scale`` is fixed, 1 unless the inner layers come from another policy (``load_policy``)."""

    score_scale: Tensor

    def __init__(self, *, feature_dim: int, history: bool, width: int, block_layers: int, levels: int):
        super().__init__()
        self.history = history
        self.scorer = ViewpointScorer(
            canvas_dim=feature_dim, width=width, n_scale=1, scales=(1.0,), centers_per_axis=POLICY_GRID,
            block_layers=block_layers, levels=levels, action_space="fixation", input_norm="none",
            groups=("ln_feat", f"history:{HISTORY_CHANNELS}") if history else ("ln_feat",))
        self.prior_weight = nn.Parameter(torch.ones(()))
        self.register_buffer("score_scale", torch.ones(()))

    def forward(self, feats: Tensor, past: Tensor, log_prior: Tensor) -> Tensor:
        """``feats`` [B, C, G, G], ``past`` [B, t, 2] fixations so far, ``log_prior`` [B, G*G] (finite)."""
        x = torch.cat([feats, history_maps(past)], 1) if self.history else feats
        return self.score_scale * self.scorer(x).flatten(1) + self.prior_weight * log_prior

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.setdefault(prefix + "score_scale", torch.ones(()))  # checkpoints from before it existed
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def load_policy(self, state: dict[str, Tensor], scale: float = 1.0) -> None:
        """Take the inner layers of another policy's scorer. The output layer, the history group (which the policy
        lacks) and the centre bias's weight stay as initialised, so a fresh head of the same seed differs only in the
        inner layers. ``scale`` does what multiplying the features before the output layer would do (up to a constant
        per picture, which the softmax ignores): a trained policy's features are far larger than fresh ones."""
        own = self.scorer.state_dict()
        history = {k for k in own if k.startswith(("frontend.proj.1.", "frontend.norm.1."))}
        if set(own) - history != set(state):
            odd = sorted((set(own) - history) ^ set(state))
            raise ValueError(f"the policy does not fit this scorer: {odd[:6]} ...")
        fresh = history | {k for k in own if k.startswith("head.1.")}  # head.1: the last 1x1 conv, features -> score
        gate = torch.cat([state["frontend.gate"], own["frontend.gate"][1:]])
        self.scorer.load_state_dict(state | {k: own[k] for k in fresh} | {"frontend.gate": gate})
        self.score_scale.fill_(scale)


class CanViTForGaze(nn.Module):
    def __init__(self, *, backbone_name: str, model_config: dict, glimpse_grid_size: int | None, head_kw: dict):
        super().__init__()
        self.canvit = CanViT(backbone=create_backbone(cast(BackboneName, backbone_name)),
                             cfg=rebuild_canvit_config(model_config))
        self.backbone_name, self.head_kw = backbone_name, dict(head_kw)
        self.glimpse_grid_size = self.canvit.glimpse_grid_size = glimpse_grid_size
        self.head = GazeHead(**{"feature_dim": self.canvit.canvas_dim, **head_kw})

    def init_state(self, *, batch_size: int, canvas_grid_size: int):
        return self.canvit.init_state(batch_size=batch_size, canvas_grid_size=canvas_grid_size)

    @classmethod
    def from_pretrained_backbone(cls, source: str | Path, *, head_kw: dict) -> CanViTForGaze:
        pre = load_pretraining(source)
        model = cls(backbone_name=pre.backbone_name, model_config=serialize_canvit_config(pre.cfg),
                    glimpse_grid_size=pre.glimpse_grid_size, head_kw=head_kw)
        model.canvit.load_state_dict({k: v for k, v in pre.state_dict().items()
                                      if not k.startswith(PRETRAINING_ONLY_PREFIXES)})  # strict
        return model

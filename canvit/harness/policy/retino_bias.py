"""A learned gaze-centred bias field of the policy (``JointPolicyConfig.retino_bias``, exp46).

The fixation scores get ``B_t[dy, dx]``, a weight map over the offset of each candidate cell from the CURRENT fixation
(in policy-grid cells), one map per saccade index. It is the motor map's own preference for saccade vectors, like the
retinotopic organisation of the superior colliculus: image-independent, part of the network's weights, trained with
everything else (PG + the training-only length constraint). ``zoom`` (inference only) reads the map at offset / zoom,
i.e. changes the retinotopic magnification: the same weights then prefer saccades ``zoom`` times as long."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

GAIN = 10.0
"""The map is ``GAIN * weight``: with the policy's Adam step (~4e-4 per step) a bias of a few nats would otherwise
take ~10^4 steps."""


class RetinoBias(nn.Module):
    def __init__(self, grid: int, rows: int = 6):
        super().__init__()
        self.grid, self.rows = grid, rows
        self.weight = nn.Parameter(torch.zeros(rows, 2 * grid - 1, 2 * grid - 1))
        self.zoom = 1.0

    def forward(self, cells: Tensor, centres: Tensor, t: int) -> Tensor:
        """[B, A] bias of the candidate cells ``cells`` [A, 2] (cy, cx in [-1, 1]) seen from ``centres`` [B, 2]."""
        g = self.grid
        off = (cells[None].float() - centres[:, None].float()) * (g / 2.0)  # [B, A, 2] offsets in cells (dy, dx)
        norm = off / (self.zoom * (g - 1))  # map index offset + g - 1, align_corners=True -> offset / (g - 1)
        grid = norm.flip(-1).unsqueeze(2)  # grid_sample wants (x, y): [B, A, 1, 2]
        w = (GAIN * self.weight[min(t - 1, self.rows - 1)]).to(grid.dtype)
        out = F.grid_sample(w[None, None].expand(off.shape[0], 1, -1, -1), grid, mode="bilinear",
                            padding_mode="border", align_corners=True)
        return out[:, 0, :, 0]

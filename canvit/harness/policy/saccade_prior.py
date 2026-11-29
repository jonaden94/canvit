"""A prior over saccade LENGTH for a fixation-grid policy (``JointPolicyConfig.saccade_prior``).

The policy is ``pi(a | s) = softmax(f(s)_a + log p_t(a | c))``: the scorer's scores plus the log of a prior that
knows only how far cell ``a`` is from the current fixation ``c``. The prior spreads ``h_t(k)``, the human share of length
bin ``k`` at saccade ``t``, evenly over the cells of that bin, so before training the policy draws human lengths in random
directions; it never says which image gets which length. Trained with a KL to this prior in place of the entropy
bonus (``JointPolicy.glimpse_loss``): every deviation must be paid for by the reward.

**Calibration** (``lr > 0``): ``h_t(k)`` is tilted per bin, ``h * exp(-price)``, and the price of a bin grows while
the policy uses it more than humans do ON AVERAGE over all images (one damped Sinkhorn step per training step). Single
images stay free; only the average is held."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import Tensor

HUMAN_FILE = Path(__file__).resolve().parents[2] / "search" / "human_saccades_cs18.json"
BIN_STARTS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 23)
"""First ``round(d / cell)`` of each length bin: single cells up to 5 cells, then wider (about 12 bins)."""


def human_counts(split: str, cond: str = "both") -> Tensor:
    """[T, fine bins] human saccade counts of COCO-Search18 (``scripts/build_human_saccades.py``). ``both``: present
    and absent trials weighted equally per saccade index, as the training batches are."""
    c = json.loads(HUMAN_FILE.read_text())["counts"][split]
    f = {k: torch.tensor(v, dtype=torch.float64) for k, v in c.items()}
    f = {k: v / v.sum(1, keepdim=True).clamp_min(1) for k, v in f.items()}
    return (f["present"] + f["absent"]) / 2 if cond == "both" else f[cond]


def length_bin(d: Tensor, cell: float, starts: Tensor) -> Tensor:
    """Distance -> length bin index."""
    return torch.bucketize((d / cell).round(), starts, right=True) - 1


def scaled_counts(fine: Tensor, s: float) -> Tensor:
    """[T, fine bins] histogram of the lengths ``fine`` describes, multiplied by ``s`` (re-binned)."""
    g = torch.zeros_like(fine)
    for k in range(fine.shape[1]):
        g[:, min(int(round(k * s)), fine.shape[1] - 1)] += fine[:, k]
    return g


PRIOR_FEATURES = 2
"""Width of :meth:`SaccadePrior.features`: the FiLM cue of a budget-conditioned policy grows by this."""


class SaccadePrior:
    """``scales`` (conditioned): a FAMILY of priors, human lengths x s for each s, one price table per s. Each training
    trial draws one s (``rows``, set by the task per batch), the policy sees log s on its FiLM cue; validation and deploy
    use ``eval_index`` (rows None). Without ``scales``: one prior (the human one), as before."""

    def __init__(self, *, vp_flat: Tensor, lr: float, device: torch.device, pooled: bool = False,
                 scales: tuple[float, ...] = (), scale_eval: float = 1.0):
        self.cells = vp_flat[:, :2].float().to(device)  # [A, 2] (cy, cx)
        self.grid = int(round(self.cells.shape[0] ** 0.5))
        self.cell = 2.0 / self.grid
        assert self.grid == 32, "the human statistics are on the 32x32 policy grid"
        fine = human_counts("train")
        if pooled:
            fine = fine[:3].mean(0, keepdim=True).expand_as(fine)
        self.starts = torch.tensor(BIN_STARTS, dtype=torch.float32, device=device)
        idx = length_bin(torch.arange(fine.shape[1]) * 1.0, 1.0, self.starts.cpu())
        h = torch.zeros(fine.shape[0], len(BIN_STARTS), dtype=torch.float64).index_add_(1, idx, fine)
        h = (h + 1e-4) / (h + 1e-4).sum(1, keepdim=True)
        self.h = h.float().to(device)  # [T, K] human share per saccade index and bin
        self.price = torch.zeros_like(self.h)
        self.lr = lr
        self.scales = tuple(scales)
        self.rows: Tensor | None = None  # conditioned: each trial's scale index [B] (training); None = eval_index
        if self.scales:
            assert scale_eval in self.scales, f"saccade_prior_scale_eval {scale_eval} not in {self.scales}"
            self.eval_index = self.scales.index(scale_eval)
            hs = [self._coarse(scaled_counts(fine, s), idx) for s in self.scales]
            self.h_all = torch.stack(hs).to(device)  # [S, T, K]
            self.price_all = torch.zeros_like(self.h_all)
            self.log_s = torch.tensor([math.log(s) for s in self.scales], device=device)

    @staticmethod
    def _coarse(fine: Tensor, idx: Tensor) -> Tensor:
        h = torch.zeros(fine.shape[0], len(BIN_STARTS), dtype=torch.float64).index_add_(1, idx, fine.double())
        return ((h + 1e-4) / (h + 1e-4).sum(1, keepdim=True)).float()

    @property
    def conditioned(self) -> bool:
        return bool(self.scales)

    def _rows(self, b: int, rows: Tensor | None) -> Tensor:
        rows = self.rows if rows is None else rows
        if rows is None or rows.shape[0] != b:
            return torch.full((b,), self.eval_index, dtype=torch.long, device=self.cells.device)
        return rows

    def features(self, b: int, rows: Tensor | None = None) -> Tensor:
        """[B, PRIOR_FEATURES] FiLM features of each row's budget: log s and (log s)^2."""
        ls = self.log_s[self._rows(b, rows)]
        return torch.stack([ls, ls * ls], dim=-1)

    def sample_rows(self, b: int, device: torch.device) -> Tensor:
        return torch.randint(len(self.scales), (b,), device=device)

    def shares(self, t: int, b: int, rows: Tensor | None = None) -> Tensor:
        """[B, K] (conditioned) or [K]: the target share per length bin."""
        return self.h_all[self._rows(b, rows), self.row(t)] if self.conditioned else self.h[self.row(t)]

    def row(self, t: int) -> int:
        return min(t - 1, self.h.shape[0] - 1)

    def bins(self, centres: Tensor) -> Tensor:
        """[B, A] length bin of every cell seen from ``centres`` [B, 2]."""
        return length_bin(torch.cdist(centres.float(), self.cells), self.cell, self.starts)

    @torch.no_grad()
    def log_prior(self, centres: Tensor, t: int) -> Tensor:
        """[B, A] normalised log prior of the fixation that ends saccade ``t`` (1-based), starting at ``centres``."""
        b = self.bins(centres)
        n = torch.zeros(b.shape[0], self.h.shape[1], device=b.device).scatter_add_(1, b, torch.ones_like(b, dtype=torch.float32))
        if self.conditioned:
            r = self._rows(b.shape[0], None)
            lp = (self.h_all[r, self.row(t)].log() - self.price_all[r, self.row(t)]) - n.clamp_min(1).log()
        else:
            lp = (self.h[self.row(t)].log() - self.price[self.row(t)]) - n.clamp_min(1).log()
        return torch.log_softmax(lp.gather(1, b), dim=1)

    @torch.no_grad()
    def usage(self, probs: Tensor, centres: Tensor) -> Tensor:
        """[B, K] the policy's share per length bin, per row."""
        b = self.bins(centres)
        return torch.zeros(b.shape[0], self.h.shape[1], device=b.device).scatter_add_(1, b, probs.float())

    @torch.no_grad()
    def update_rows(self, t: int, usage: Tensor) -> None:
        """One price step per budget from this batch's per-row usage [B, K] (conditioned) or its mean (not)."""
        if not self.conditioned:
            return self.update(t, usage.mean(0))
        if self.lr <= 0:
            return
        r, rows = self.row(t), self._rows(usage.shape[0], None)
        for s in rows.unique().tolist():
            h = self.h_all[s, r]
            p = self.price_all[s, r] + self.lr * ((usage[rows == s].mean(0) + 1e-3) / (h + 1e-3)).log()
            self.price_all[s, r] = (p - (p * h).sum()).clamp(-12, 12)

    @torch.no_grad()
    def update(self, t: int, usage: Tensor) -> None:
        """One price step from this batch's average usage [K] at saccade ``t``."""
        if self.lr <= 0:
            return
        r = self.row(t)
        p = self.price[r] + self.lr * ((usage + 1e-3) / (self.h[r] + 1e-3)).log()
        self.price[r] = (p - (p * self.h[r]).sum()).clamp(-12, 12)

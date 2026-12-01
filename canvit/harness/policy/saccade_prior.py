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
    """``mode='loss'`` (exp46): the prior is not added to the scores; :meth:`hist_penalty` holds the batch-average
    length histogram at the human one through the network's own weights (training only).

    ``scales`` (conditioned): a FAMILY of priors, human lengths x s for each s, one price table per s. Each training
    trial draws one s (``rows``, set by the task per batch), the policy sees log s on its FiLM cue; validation and deploy
    use ``eval_index`` (rows None). Without ``scales``: one prior (the human one), as before."""

    def __init__(self, *, vp_flat: Tensor, lr: float, device: torch.device, pooled: bool = False,
                 scales: tuple[float, ...] = (), scale_eval: float = 1.0, mode: str = "output", reg: str = "kl",
                 hist_kl: float = 0.01, hist_lr: float = 1.0, hist_lambda0: float = 0.0, hist_ema: float = 0.0):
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
        self.mode, self.reg, self.hist_kl, self.hist_lr = mode, reg, hist_kl, hist_lr
        self.hist_ema, self._hist_lambda0 = hist_ema, float(hist_lambda0)  # 'loss' mode: lambda_t per saccade index
        self.scales = tuple(scales)
        self.rows: Tensor | None = None  # conditioned: each trial's scale index [B] (training); None = eval_index
        if self.scales:
            assert scale_eval in self.scales, f"saccade_prior_scale_eval {scale_eval} not in {self.scales}"
            self.eval_index = self.scales.index(scale_eval)
            hs = [self._coarse(scaled_counts(fine, s), idx) for s in self.scales]
            self.h_all = torch.stack(hs).to(device)  # [S, T, K]
            self.price_all = torch.zeros_like(self.h_all)
            self.log_s = torch.tensor([math.log(s) for s in self.scales], device=device)
        # 'loss' mode: lambda per (budget, saccade index) and the running average histograms (hist_ema > 0)
        target = self.h_all if self.scales else self.h[None]
        self.hist_lambda = torch.full(target.shape[:2], self._hist_lambda0, device=device)
        self.hist_avg = target.clone()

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

    def hist_penalty(self, probs: Tensor, centres: Tensor, t: int) -> tuple[Tensor, Tensor, Tensor]:
        """``loss`` mode: (penalty with grad, KL per group [G] detached, group ids [G]) for the policy's ``probs``
        [B, A] from ``centres`` [B, 2] at saccade ``t``. A group = the trials of one budget (conditioned) or all
        trials. Per group, avg = the mean of its trials' mass per length bin; penalty = lambda * KL(avg || target)
        (``hist_ema`` 0), or lambda * sum_k g_k avg_k with g = log(running avg / target) (the gradient of the running
        KL with respect to this batch), weighted by the group's share of the batch. Either way the gradient on a
        trial's scores is lambda / B * pi(a) * (g(bin a) - E_pi g): exp45's price, but paid into the weights."""
        b = self.bins(centres)
        use = torch.zeros(b.shape[0], self.h.shape[1], device=b.device, dtype=probs.dtype).scatter_add(1, b, probs)
        r = self.row(t)
        rows = self._rows(b.shape[0], None) if self.conditioned else torch.zeros(b.shape[0], dtype=torch.long, device=b.device)
        groups = rows.unique()
        pen, kls = use.sum() * 0.0, []
        for gi in groups.tolist():
            m = rows == gi
            avg = use[m].mean(0).clamp_min(1e-8)
            h = self.h_all[gi, r] if self.conditioned else self.h[r]
            lam = float(self.hist_lambda[gi, r])  # a number: hist_step edits lambda in place
            w = m.float().mean()
            if self.hist_ema <= 0:
                kl = (avg * (avg / h).log()).sum()
                pen = pen + w * lam * kl
                kls.append(kl.detach())
                continue
            with torch.no_grad():
                self.hist_avg[gi, r] = self.hist_ema * self.hist_avg[gi, r] + (1 - self.hist_ema) * avg.detach()
                run = self.hist_avg[gi, r].clamp_min(1e-8)
                g = (run / h).log()
            pen = pen + w * lam * (g * avg).sum()
            kls.append((run * g).sum())
        return pen, torch.stack(kls), groups

    @torch.no_grad()
    def hist_step(self, t: int, kl: Tensor, groups: Tensor) -> None:
        """Dual ascent on lambda per group: up while its KL is above the budget, down below."""
        r = self.row(t)
        self.hist_lambda[groups, r] = (self.hist_lambda[groups, r] + self.hist_lr * (kl - self.hist_kl)).clamp(0.0, 1000.0)

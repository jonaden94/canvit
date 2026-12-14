"""Single-block recurrence for the CanViT backbone: bViT and reViT, behind one switch.

Three papers, one config (:class:`RecurrenceConfig`). ``enabled=False`` (the default) builds
the standard backbone of independent blocks, bit-identical to before this module existed.

* **bViT** — Byra et al., *Investigating Single-Block Recurrence in Vision Transformers for
  Image Recognition*, arXiv:2605.10661. ONE transformer block applied ``depth`` times.
  ``n_experts=1``.
* **reViT** — Bulat et al., *One Block, Multiple Depths: Recurrent Vision Transformers with
  Depth-Programmed Experts*, arXiv:2610.12448. The same shared block, but its FFN is a bank
  of ``E`` experts whose WEIGHTS are merged per step (Eq. 1-3)::

      s_t = t / (L - 1),   g_t = softmax(psi(s_t)),   W_t = sum_e g_t,e * W_e

  and only the merged FFN touches the tokens. The gate depends on depth alone (the same
  for every image and token), so this is not token routing. Trained with three auxiliary
  losses (Eq. 6, 8, 9) that depend on parameters only: :func:`aux_losses`.

* **Variable depth** — Burzio et al., *Déjà View: Looping Transformers for Multi-View 3D
  Reconstruction*, arXiv:2605.30215. The bViT block, but every optimizer step draws its own
  number of block evaluations ``K`` in ``[depth_min, depth]`` (:func:`sample_depth`), so ONE
  checkpoint runs at any ``K`` of that range. ``time_cond`` adds the paper's gates (Eq. 2):
  step ``k`` of ``K`` is told the interval ``(k/K, (k+1)/K)``, see :class:`TimeGates`.

Ported from the standalone ImageNet implementation in ``recurrent-vit`` (``rvit/model.py``),
which reproduces bViT's ViT-S / bViT-S ImageNet numbers.

How it maps onto CanViT (see ``ViTBackbone``):

* ``backbone.n_blocks`` stays the COMPUTATIONAL depth (number of block evaluations), so the
  canvas read/write schedule (``compute_rw_positions``), the per-block token modulation and
  the forward loop all keep their meaning.
* ``backbone.blocks`` holds only ``n_templates`` parameterised blocks; step ``t`` runs
  ``blocks[t % n_templates]`` (bViT Table 3 "(2B,6S)" = 2 blocks looped 6 times).
* Canvas read/write cross-attention is NOT shared: every read/write position keeps its own
  weights, exactly as in the non-recurrent model. Only the ViT trunk recurs. At a smaller
  ``K`` the schedule is recomputed for ``K`` and the FIRST modules are used (the i-th read of
  the glimpse is always module i). ``share_canvas_attn`` loops them too: one read and one
  write module, for every position.
* ``n_blocks`` is the LARGEST trained depth and the default at inference; the depth in force
  is ``backbone.active_depth``, changed only inside ``with backbone.at_depth(K):``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class RecurrenceConfig:
    """bViT / reViT recurrence of the CanViT backbone. Off by default."""

    enabled: bool = False
    """Master switch. False (default) -> standard backbone (``n_blocks`` independent blocks),
    every other field ignored, bit-identical to a model built before this option existed."""
    depth: int | None = None
    """Computational depth L = number of block evaluations per glimpse. ``None`` -> the
    registry depth of the backbone (12 for vits16 / vitb16, 24 for vitl16)."""
    n_templates: int = 1
    """Parameter depth: number of independently parameterised blocks; step ``t`` runs
    template ``t % n_templates``. 1 = full sharing (bViT / reViT). Must divide ``depth``."""
    n_experts: int = 1
    """1 = bViT (plain FFN). >1 = reViT: an expert bank of this size in every template,
    merged per step by a depth router. The reViT paper's default is 4."""
    router_hidden: int = 16
    """Hidden width of the reViT depth router psi (paper App. A.1: 16)."""
    step_embed: bool = False
    """bViT-TE (bViT App. B, Eq. 8): add a learned, zero-initialised per-step vector to every
    token before each step, so the shared block can tell the steps apart."""
    lambda_bal: float = 1e-2
    """reViT balance loss weight (Eq. 6). Training-only; ignored when ``n_experts == 1``."""
    lambda_z: float = 1e-3
    """reViT router z-loss weight (Eq. 8)."""
    lambda_div: float = 1e-3
    """reViT expert-diversity loss weight (Eq. 9)."""
    depth_min: int = 0
    """Variable depth (DéjàView Sec. 3.4): while the backbone trains, each optimizer step
    draws ``K`` in ``[depth_min, depth]``, one ``K`` for the whole rollout (every glimpse,
    every branch, every rank) unless ``depth_per_glimpse``. 0 = fixed depth. Evaluation uses ``depth`` unless told
    otherwise. Needs ``n_templates=1``, ``n_experts=1`` and ``step_embed=False``."""
    depth_sampler: Literal["beta21", "uniform"] = "beta21"
    """``beta21``: K ~ Beta(2, 1) scaled into the range and rounded, the paper's choice; it
    favours large K (mean ``depth_min + 2/3 * (depth - depth_min)``). ``uniform``: all K
    equally often, better at the smallest K and worse at the largest (paper Table 11)."""
    depth_per_glimpse: bool = False
    """Variable depth only: draw a new, independent ``K`` for every glimpse (and branch)
    instead of one per rollout, so the model is trained on mixed schedules such as 8, 8, 16,
    16. Same distribution per glimpse, so the mean cost is unchanged."""
    time_cond: bool = False
    """DéjàView time gates (Eq. 2): channel scales on the attention branch, the MLP branch
    and the block output, computed from the step's time interval. Identity at init."""
    time_hidden: int = 128
    """Hidden width of the time-gate MLP (paper does not state one; 128 as in rvit)."""
    time_freq_dim: int = 64
    """Sinusoidal embedding width per time value (paper does not state one)."""
    share_canvas_attn: bool = False
    """Loop the canvas read/write cross-attention as well: one read and one write module for
    all positions. Required to run at ``K > depth`` (there is no module for the extra
    positions otherwise)."""

    def __post_init__(self) -> None:
        assert self.n_templates >= 1, f"n_templates must be >= 1, got {self.n_templates}"
        assert self.n_experts >= 1, f"n_experts must be >= 1, got {self.n_experts}"
        assert self.depth is None or self.depth >= 1, f"depth must be >= 1, got {self.depth}"
        assert self.router_hidden >= 1
        assert self.time_hidden >= 1 and self.time_freq_dim % 2 == 0
        assert self.depth_min >= 0, f"depth_min must be >= 0, got {self.depth_min}"
        assert self.depth_min or not self.depth_per_glimpse, "depth_per_glimpse needs depth_min > 0"
        assert not self.depth_min or self.depth_agnostic, (
            "variable depth (depth_min > 0) needs n_templates=1, n_experts=1 and step_embed=False: "
            "the others tie parameters to a fixed step index"
        )

    @property
    def depth_agnostic(self) -> bool:
        """No trunk parameter belongs to a particular step, so any number of steps runs."""
        return self.n_templates == 1 and self.n_experts == 1 and not self.step_embed


def sample_depth(
    rec: RecurrenceConfig, depth: int, *, seed: int, step: int, branch: int = 0, glimpse: int = 0,
) -> int:
    """``K`` for optimizer step ``step``; ``depth`` (the largest) when depth is fixed.
    ``branch`` and ``glimpse`` matter only with ``depth_per_glimpse``.

    A function of the arguments only: every DDP rank and every resumed SLURM job draws the
    same ``K`` without communication, and no global RNG is consumed.
    """
    if not rec.depth_min:
        return depth
    if rec.depth_per_glimpse:  # a string seed is hashed (sha512), so neighbours are independent
        rng = random.Random(f"{seed}/{step}/{branch}/{glimpse}")
    else:
        rng = random.Random(seed * 1_000_003 + step)
    if rec.depth_sampler == "uniform":
        return rng.randint(rec.depth_min, depth)
    return round(rec.depth_min + rng.betavariate(2.0, 1.0) * (depth - rec.depth_min))


def eval_depths(rec: RecurrenceConfig, depth: int) -> list[int]:
    """The extra depths validated besides ``depth``: ``depth_min`` and every multiple of 4
    below ``depth``, plus ``depth + 4`` and ``depth + 8`` (extrapolation) when the canvas
    attention is shared. Empty for a fixed-depth model."""
    if not rec.depth_min:
        return []
    ks = {rec.depth_min} | {k for k in range(4, depth, 4) if k > rec.depth_min}
    if rec.share_canvas_attn:
        ks |= {depth + 4, depth + 8}
    return sorted(ks)


class TimeGates(nn.Module):
    """DéjàView Eq. 2: ``(s_attn, s_mlp, s_out) = 1 + MLP(gamma(t_k, t_{k+1}))``, t_k = k/K.

    ``gamma`` concatenates sinusoidal embeddings of both interval ends. The output layer is
    zero-initialised, so all scales start at exactly 1 (= the plain block). They depend on
    ``(k, K)`` only, never on the image. Conditioning on the interval instead of the step
    index is what lets one block tell "step 4 of 4" from "step 4 of 16".
    """

    def __init__(self, dim: int, hidden: int, freq_dim: int) -> None:
        super().__init__()
        self.dim, self.freq_dim = dim, freq_dim
        self.fc1 = nn.Linear(2 * freq_dim, hidden)
        self.fc2 = nn.Linear(hidden, 3 * dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # fc1 keeps PyTorch's default init, as in DepthRouter.
        self.fc1.reset_parameters()
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def _embed(self, t: Tensor) -> Tensor:
        """``[K]`` times in [0, 1] -> ``[K, freq_dim]``."""
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        args = 1000.0 * t[:, None] * freqs[None]  # diffusion-style timestep scale
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, depth: int) -> Tensor:
        """``[depth, 3, dim]`` scales for a ``depth``-step pass. Always fp32: in bf16, values
        near 1 are quantised in steps of ~0.008."""
        device = self.fc1.weight.device
        with torch.autocast(device_type=device.type, enabled=False):
            t = torch.arange(depth + 1, device=device, dtype=torch.float32) / depth
            emb = torch.cat([self._embed(t[:-1]), self._embed(t[1:])], dim=-1)
            return (1.0 + self.fc2(F.silu(self.fc1(emb)))).view(depth, 3, self.dim)


class ExpertMLP(nn.Module):
    """GELU MLP stored as a bank of ``n_experts`` experts (reViT Eq. 2-3).

    Given a gate ``g`` (``[E]``, sums to 1) the expert weights AND biases are merged first;
    only the merged MLP is applied to the tokens, so the cost per token equals one MLP.
    Same math as ``canvit.core.backbone.vit.MLP`` (``fc2(gelu(fc1(x)))``).
    """

    def __init__(self, dim: int, hidden_dim: int, n_experts: int) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.w1 = nn.Parameter(torch.empty(n_experts, hidden_dim, dim))
        self.b1 = nn.Parameter(torch.empty(n_experts, hidden_dim))
        self.w2 = nn.Parameter(torch.empty(n_experts, dim, hidden_dim))
        self.b2 = nn.Parameter(torch.empty(n_experts, dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """trunc_normal(0.02) per expert, zero biases — CanViT's / DINOv3's Linear init."""
        nn.init.trunc_normal_(self.w1, std=0.02)
        nn.init.trunc_normal_(self.w2, std=0.02)
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)

    def forward(self, x: Tensor, gate: Tensor | None) -> Tensor:
        assert gate is not None, "ExpertMLP needs a depth gate (reViT); got None"
        g = gate.to(self.w1.dtype)
        w1 = torch.einsum("e,eij->ij", g, self.w1)
        b1 = g @ self.b1
        w2 = torch.einsum("e,eij->ij", g, self.w2)
        b2 = g @ self.b2
        return F.linear(F.gelu(F.linear(x, w1, b1)), w2, b2)

    def flat_experts(self) -> Tensor:
        """``[E, P]``: each expert's full parameter vector q_e (reViT Eq. 9)."""
        return torch.cat([self.w1.flatten(1), self.b1, self.w2.flatten(1), self.b2], dim=1)


class DepthRouter(nn.Module):
    """psi: R -> R^E. 2-layer MLP (SiLU), zero-initialised output => uniform gates at init."""

    def __init__(self, n_experts: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(1, hidden)
        self.fc2 = nn.Linear(hidden, n_experts)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # fc1 keeps PyTorch's default init ON PURPOSE (as in rvit): the backbone-wide
        # trunc_normal(0.02) + zero-bias init would make silu(fc1(s)) ~ 0 for every s, i.e.
        # the router would see almost no depth signal and learn very slowly.
        self.fc1.reset_parameters()
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, s: Tensor) -> Tensor:
        """``s``: ``[L, 1]`` depth coordinates -> logits ``[L, E]``."""
        return self.fc2(F.silu(self.fc1(s)))


def aux_losses(logits: Tensor, expert_banks: list[ExpertMLP]) -> dict[str, Tensor]:
    """reViT auxiliary losses, in fp32 (Eq. 6, 8, 9). Depend on parameters only, not data.

    * ``bal``: 1 - H(g_t)/log E, averaged over steps (Eq. 6) — keeps gates from going
      one-hot too early.
    * ``z``: (logsumexp z_t)^2 averaged over steps (Eq. 8) — keeps router logits small.
    * ``div``: mean squared pairwise cosine between experts' flattened parameters (Eq. 9),
      averaged over templates — keeps experts from collapsing into copies.
    """
    E = expert_banks[0].n_experts
    with torch.autocast(device_type=logits.device.type, enabled=False):
        z = logits.float()
        g = torch.softmax(z, dim=-1)
        ent = -(g * torch.log(g.clamp_min(1e-12))).sum(-1)
        bal = (1.0 - ent / math.log(E)).mean()
        zl = torch.logsumexp(z, dim=-1).pow(2).mean()
        iu = torch.triu_indices(E, E, offset=1, device=z.device)
        div = z.new_zeros(())
        for bank in expert_banks:
            q = F.normalize(bank.flat_experts().float(), dim=1)
            div = div + (q @ q.t())[iu[0], iu[1]].pow(2).mean()
        div = div / len(expert_banks)
    return {"bal": bal, "z": zl, "div": div}


@torch.no_grad()
def expert_weight_cos_max(expert_banks: list[ExpertMLP]) -> float:
    """Max pairwise cosine between experts' WEIGHT matrices (w1, w2; biases excluded),
    averaged over templates. Diagnostic: -> 1.0 means the experts collapsed into copies
    (then the router gets no gradient). ``div`` includes the biases and can look healthy
    while the weights are identical — seen in rvit's reViT-S deit3 run (2026-11-18)."""
    vals = []
    for bank in expert_banks:
        q = F.normalize(torch.cat([bank.w1.flatten(1), bank.w2.flatten(1)], 1).float(), dim=1)
        c = q @ q.t()
        vals.append(c[~torch.eye(len(c), dtype=torch.bool, device=c.device)].max())
    return torch.stack(vals).mean().item()


__all__ = [
    "DepthRouter", "ExpertMLP", "RecurrenceConfig", "TimeGates", "aux_losses", "eval_depths",
    "expert_weight_cos_max", "sample_depth",
]

"""Validation statistics of the saccade-prior work: how human the saccade LENGTHS are over all images, and how much
fixations and lengths depend on the image. Collected per rule over one validation pass (``_evaluate_pass``)."""

from __future__ import annotations

import torch
from torch import Tensor

from canvit.harness.policy.saccade_prior import human_counts


def _spearman(a: Tensor, b: Tensor) -> float:
    if a.numel() < 3:
        return 0.0
    r = torch.stack([a.argsort().argsort().float(), b.argsort().argsort().float()])
    return float(torch.corrcoef(r)[0, 1].nan_to_num(0.0))


class SaccadeStats:
    """One rule's collector. ``add`` takes a rollout's fixation centres, and for a learned policy its action
    distributions (``probs[t - 1]`` [B, A] chose fixation t)."""

    def __init__(self, T: int, cells: Tensor):
        self.T, self.cells = T, cells.float()  # [A, 2] (cy, cx)
        self.grid = int(round(self.cells.shape[0] ** 0.5))
        self.cell = 2.0 / self.grid
        self.len: list[Tensor] = []  # [B, T-1] taken lengths
        self.tgt: list[Tensor] = []  # [B, T-1] target distance from the fixation each saccade starts at (inf: absent)
        self.present: list[Tensor] = []
        self.p: dict[int, dict[str, list[Tensor]]] = {t: {} for t in range(1, T)}

    @torch.no_grad()
    def add(self, centres: list[Tensor], *, boxes: Tensor, present: Tensor, probs: list[Tensor] | None) -> None:
        c = torch.stack(centres, dim=1).float()  # [B, T, 2]
        self.len.append((c[:, 1:] - c[:, :-1]).norm(dim=-1).cpu())
        self.present.append(present.cpu())
        b = boxes.float()[:, None] if boxes.dim() == 2 else boxes.float()
        ok = ~torch.isnan(b).any(-1)
        bb = torch.nan_to_num(b)
        mid = torch.stack([(bb[..., 1] + bb[..., 3]) / 2, (bb[..., 0] + bb[..., 2]) / 2], dim=-1)  # (cy, cx)
        self.tgt.append(torch.stack([(mid - c[:, t - 1, None]).norm(dim=-1).masked_fill(~ok, float("inf")).amin(1)
                                     for t in range(1, self.T)], dim=1).cpu())
        if not probs:
            return
        x, y = self.cells[:, 1][None, :, None], self.cells[:, 0][None, :, None]
        ins = ((x >= bb[:, None, :, 0]) & (x <= bb[:, None, :, 2]) & (y >= bb[:, None, :, 1])
               & (y <= bb[:, None, :, 3]) & ok[:, None]).any(-1).float()  # [B, A]
        for t, p in enumerate(probs, 1):
            cur = c[:, t - 1]
            d = torch.cdist(cur, self.cells)
            k = (d / self.cell).round().long().clamp(max=46)
            use = torch.zeros(p.shape[0], 47, device=p.device).scatter_add_(1, k, p)
            tgt = (mid - cur[:, None]).norm(dim=-1).masked_fill(~ok, float("inf")).amin(1)
            # the same trial's target box, and the next present trial's one seen from HERE (the chance level)
            own, oth = torch.zeros_like(tgt), torch.zeros_like(tgt)
            i = present.nonzero().flatten()
            if len(i) > 1:
                own[i] = (p[i] * ins[i]).sum(1)
                oth[i] = (p[i] * ins[i.roll(1)]).sum(1)
            rec = {"use": use, "el": (p * d).sum(1), "tgt": tgt, "own": own, "oth": oth,
                   "H": -(p * p.clamp_min(1e-12).log()).sum(1), "pres": present}
            for key, v in rec.items():
                self.p[t].setdefault(key, []).append(v.cpu())

    def result(self) -> dict[str, float]:
        out: dict[str, float] = {}
        L, pres, tg = torch.cat(self.len), torch.cat(self.present), torch.cat(self.tgt)
        human = human_counts("valid")
        w1s = []
        for t in range(1, self.T):
            k = (L[:, t - 1] / self.cell).round().long().clamp(max=46)
            hist = {v: torch.bincount(k[pres == v], minlength=47).double() for v in (True, False)}
            q = sum(h / h.sum().clamp_min(1) for h in hist.values()) / 2  # trials weighted as the human statistics
            h = human[t - 1]
            w1 = float((q.cumsum(0) - h.cumsum(0)).abs().sum() * self.cell)
            w1s.append(w1)
            out[f"sacc_w1_t{t}"], out[f"sacc_tv_t{t}"] = w1, float((q - h).abs().sum() / 2)
            out[f"sacc_len_sd_t{t}"] = float(L[:, t - 1].std())
            # humans (COCO-Search18 valid, same units): 0.36 / 0.77 / 0.69 at t1 / t2 / t3
            out[f"len_rho_taken_t{t}"] = _spearman(L[pres, t - 1], tg[pres, t - 1])
            r = {key: torch.cat(v) for key, v in self.p[t].items()}
            if not r:
                continue
            m = r["use"].mean(0).clamp_min(1e-12)
            hi = -(r["use"].clamp_min(1e-12).log() * r["use"]).sum(1).mean()
            out[f"len_mi_t{t}"] = float(-(m * m.log()).sum() - hi)
            pr = r["pres"]
            out[f"len_rho_target_t{t}"] = _spearman(r["el"][pr], r["tgt"][pr])
            out[f"own_mass_t{t}"], out[f"oth_mass_t{t}"] = float(r["own"][pr].mean()), float(r["oth"][pr].mean())
            out[f"entropy_present_t{t}"] = float(r["H"][pr].mean())
            out[f"entropy_absent_t{t}"] = float(r["H"][~pr].mean()) if bool((~pr).any()) else 0.0
        out["sacc_w1"] = sum(w1s) / len(w1s)
        return out

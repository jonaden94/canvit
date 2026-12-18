"""Tables and figures for the glimpse x depth budget study (CPU part; reads collect.py output).

    python scripts/depth_budget/report.py --out DIR      # reads DIR/raw/*.npz, writes DIR/report/

Writes ``report/figures/*.png`` (+ ``.pdf``), ``report/tables/*.csv`` and ``report/report.md``.
Every number is the LAST glimpse's score, averaged over the same images for every schedule,
so differences between schedules of one model are paired. ``±`` is one standard error over
images (paired for differences). "Best" schedules are chosen on half of the images and
scored on the other half, so picking the max of many noisy schedules does not inflate them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import schedules as S  # noqa: E402

# ---------------------------------------------------------------- style (dataviz reference palette)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY = "#8c8c8c"
ARMS = ["vk-tc", "vk-tc-sl", "vk-tc-pg", "vk-tc-pg-sl"]
ARM_LABEL = {
    "vk-tc": "K per rollout, loss at end",
    "vk-tc-sl": "K per rollout, loss every write",
    "vk-tc-pg": "K per glimpse, loss at end",
    "vk-tc-pg-sl": "K per glimpse, loss every write",
    "bvit-k12": "bViT fixed K=12 (exp48)",
}
ARM_COLOR = {a: SLOT[i] for i, a in enumerate(ARMS)} | {"bvit-k12": GRAY}
ARM_LS = {"vk-tc": "-", "vk-tc-sl": "--", "vk-tc-pg": "-", "vk-tc-pg-sl": "--", "bvit-k12": ":"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGE = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f18a8a", "#b8292a"])
METRICS = {"top1": "IN1k top-1 (%)", "cls_cos": "CLS cosine to teacher", "scene_cos": "scene cosine to teacher"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "figure.dpi": 150, "savefig.bbox": "tight",
})


# ---------------------------------------------------------------- data
class Run:
    def __init__(self, path: Path):
        d = np.load(path)
        self.meta = json.loads(str(d["meta"]))
        self.arm, self.step = self.meta["name"].split("@")
        self.step = int(self.step)
        self.policy = self.meta["policy"]
        self.keys = self.meta["schedules"]
        self.idx = {k: i for i, k in enumerate(self.keys)}
        self.m = {"top1": d["correct"].astype(np.float32) * 100,
                  "cls_cos": d["cls_cos"].astype(np.float32),
                  "scene_cos": d["scene_cos"].astype(np.float32),
                  "conf": d["conf"].astype(np.float32)}
        self.teacher_top1 = float(d["teacher_correct"].mean() * 100)
        self.N = d["labels"].shape[0]

    def has(self, s) -> bool:
        return (s if isinstance(s, str) else S.key(s)) in self.idx

    def v(self, s, metric: str) -> np.ndarray:
        return self.m[metric][self.idx[s if isinstance(s, str) else S.key(s)]]

    def mean(self, s, metric):
        return float(self.v(s, metric).mean())

    def se(self, s, metric):
        x = self.v(s, metric)
        return float(x.std(ddof=1) / np.sqrt(len(x)))

    def dse(self, a, b, metric):
        d = self.v(a, metric) - self.v(b, metric)
        return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))

    def label(self):
        pol = {"c2f": "", "random": " [full, then random]", "randall": " [all random]"}[self.policy]
        return f"{ARM_LABEL.get(self.arm, self.arm)} @ {self.step // 1000}k{pol}"


def fmt(m, se, metric):
    return f"{m:.1f} ± {se:.1f}" if metric == "top1" else f"{m:.4f} ± {se:.4f}"


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def cost(key: str) -> int:
    return sum(map(int, key.split("-")))


def schedule(key: str) -> tuple[int, ...]:
    return tuple(map(int, key.split("-")))


def halves(N: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    p = rng.permutation(N)
    return p[: N // 2], p[N // 2:]


def best_cv(run: Run, keys: list[str], metric: str):
    """Pick the best schedule on one half of the images and score it on the other half, so the
    max over many noisy schedules is not inflated. Returns (schedule, held-out mean)."""
    a, b = halves(run.N)
    sel = max(keys, key=lambda k: run.v(k, metric)[a].mean())
    return sel, float(run.v(sel, metric)[b].mean())


# ---------------------------------------------------------------- figures
def uniform_keys(run: Run, K: int) -> list[str]:
    return [S.key((K,) * n) for n in range(1, S.NMAX + 1) if run.has((K,) * n)]


def envelope(points: list[tuple[int, float]]):
    """Upper envelope: best value reachable with at most x blocks."""
    pts = sorted(points)
    xs, ys, best = [], [], -np.inf
    for x, y in pts:
        if y > best:
            best = y
            xs.append(x)
            ys.append(y)
    return xs, ys


def fig_frontier(runs: list[Run], metric: str, out: Path, tag: str):
    """Uniform schedules: one line per K (n = 1..10 along the line), x = total blocks."""
    n = len(runs)
    fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 3.4), sharey=True, squeeze=False)
    for ax, r in zip(axs[0], runs):
        for K in range(S.KMIN, S.KMAX + 1, 2):
            ks = uniform_keys(r, K)
            if not ks:
                continue
            c = BLUES((K - S.KMIN) / (S.KMAX - S.KMIN) * 0.85 + 0.15)
            ax.plot([cost(k) for k in ks], [r.mean(k, metric) for k in ks], color=c, lw=1.4,
                    marker="o", ms=2.5, label=f"K={K}" if K % 4 == 0 else None)
        for b in S.BUDGETS:
            ax.axvline(b, color=TEXT2, lw=0.6, alpha=0.5)
        ax.set_title(r.label(), fontsize=8.5)
        ax.set_xlabel("total blocks (= sum of K over glimpses)")
        ax.set_xlim(0, 165)
    axs[0][0].set_ylabel(METRICS[metric])
    axs[0][-1].legend(title="depth per glimpse", fontsize=7, title_fontsize=7, loc="lower right")
    fig.suptitle("Same K in every glimpse (even K shown): each line adds glimpses 1 → 10; "
                 "vertical lines: 32 / 48 / 64 blocks",
                 fontsize=9, color=TEXT2)
    save(fig, out, f"{tag}_frontier_uniform_{metric}")


def fig_envelopes(runs: list[Run], metric: str, out: Path, name: str, title: str, allkeys: bool):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for r in runs:
        keys = r.keys if allkeys else [k for k in r.keys if len(set(schedule(k))) == 1]
        xs, ys = envelope([(cost(k), r.mean(k, metric)) for k in keys])
        ax.step(xs, ys, where="post", color=ARM_COLOR.get(r.arm, GRAY), ls=ARM_LS.get(r.arm, "-"),
                label=r.label())
    for b in S.BUDGETS:
        ax.axvline(b, color=TEXT2, lw=0.6, alpha=0.5)
    ax.set_xlabel("total blocks")
    ax.set_ylabel(METRICS[metric])
    ax.set_xlim(0, 165)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    save(fig, out, name)


def fig_heatmap(runs: list[Run], metric: str, out: Path, tag: str):
    n = len(runs)
    fig, axs = plt.subplots(1, n, figsize=(3.3 * n, 3.6), squeeze=False)
    Ks = list(range(S.KMIN, S.KMAX + 1))
    ns = list(range(1, S.NMAX + 1))
    allv = [r.mean((K,) * g, metric) for r in runs for K in Ks for g in ns if r.has((K,) * g)]
    lo, hi = np.percentile(allv, 5), max(allv)
    for ax, r in zip(axs[0], runs):
        M = np.full((len(ns), len(Ks)), np.nan)
        for i, g in enumerate(ns):
            for j, K in enumerate(Ks):
                if r.has((K,) * g):
                    M[i, j] = r.mean((K,) * g, metric)
        ax.imshow(M, origin="lower", cmap=BLUES, vmin=lo, vmax=hi, aspect="auto")
        for i, g in enumerate(ns):
            for j, K in enumerate(Ks):
                if not np.isnan(M[i, j]) and K % 2 == 0:
                    v = M[i, j]
                    ax.text(j, i, f"{v:.0f}" if metric == "top1" else f"{v:.2f}"[1:], ha="center",
                            va="center", fontsize=5.5, color="white" if v > (lo + hi) / 2 else TEXT)
        kk = np.linspace(S.KMIN, S.KMAX, 100)
        for b in S.BUDGETS:  # iso-budget curves n * K = b
            gg = b / kk
            ok = (gg >= 1) & (gg <= S.NMAX)
            ax.plot(kk[ok] - S.KMIN, gg[ok] - 1, color=SLOT[1], lw=1.2)
            ax.text(kk[ok][-1] - S.KMIN, gg[ok][-1] - 1 - 0.35, f"{b}", color=SLOT[1], fontsize=7, ha="right")
        ax.set_xticks(range(len(Ks)), Ks, fontsize=6.5)
        ax.set_yticks(range(len(ns)), ns)
        ax.set_xlabel("depth K per glimpse")
        ax.set_title(r.label(), fontsize=8.5)
        ax.grid(False)
    axs[0][0].set_ylabel("number of glimpses")
    fig.suptitle(f"{METRICS[metric]} for uniform schedules (orange: equal-budget curves n·K = 32, 48, 64)",
                 fontsize=9, color=TEXT2)
    save(fig, out, f"{tag}_heatmap_{metric}")


def budget_table(runs: list[Run], metric: str) -> pd.DataFrame:
    rows = []
    for r in runs:
        for b in S.BUDGETS:
            uni = [S.key((b // n,) * n) for n in range(1, S.NMAX + 1)
                   if b % n == 0 and S.KMIN <= b // n <= S.KMAX and r.has((b // n,) * n)]
            if not uni:
                continue
            ref = max(uni, key=lambda k: r.mean(k, metric))
            for k in uni:
                d, dse = r.dse(k, ref, metric)
                rows.append(dict(model=r.label(), arm=r.arm, step=r.step, budget=b, kind="uniform",
                                 schedule=k, glimpses=len(schedule(k)), mean=r.mean(k, metric),
                                 se=r.se(k, metric), delta_vs_best_uniform=d, delta_se=dse))
            mixed = [k for k in r.keys if cost(k) == b and len(set(schedule(k))) > 1]
            if mixed:
                sel, held = best_cv(r, mixed, metric)
                _, hb = halves(r.N)
                ref_b = float(r.v(ref, metric)[hb].mean())
                rows.append(dict(model=r.label(), arm=r.arm, step=r.step, budget=b,
                                 kind=f"best of {len(mixed)} mixed (held-out half)", schedule=sel,
                                 glimpses=len(schedule(sel)), mean=held, se=r.se(sel, metric) * np.sqrt(2),
                                 delta_vs_best_uniform=held - ref_b, delta_se=np.nan))
    return pd.DataFrame(rows)


def fig_budget_bars(runs: list[Run], metric: str, out: Path, tag: str):
    df = budget_table(runs, metric)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, b in zip(axs, S.BUDGETS):
        sub = df[df.budget == b]
        cats = list(dict.fromkeys(sub[sub.kind == "uniform"].sort_values("glimpses").schedule))
        labels = [f"{len(schedule(c))}×{schedule(c)[0]}" for c in cats] + ["best mixed"]
        w = 0.8 / len(runs)
        for i, r in enumerate(runs):
            s = sub[sub.model == r.label()]
            vals = [s[s.schedule == c]["mean"].values[0] if c in s.schedule.values else np.nan for c in cats]
            ses = [s[s.schedule == c]["se"].values[0] if c in s.schedule.values else np.nan for c in cats]
            mx = s[s.kind != "uniform"]
            vals.append(mx["mean"].values[0] if len(mx) else np.nan)
            ses.append(mx["se"].values[0] if len(mx) else np.nan)
            x = np.arange(len(labels)) + (i - (len(runs) - 1) / 2) * w
            ax.bar(x, vals, w * 0.9, color=ARM_COLOR.get(r.arm, GRAY), label=r.label() if b == 32 else None,
                   yerr=ses, error_kw=dict(lw=0.8, ecolor=TEXT2))
        ax.set_xticks(range(len(labels)), labels)
        ax.set_title(f"budget {b} blocks", fontsize=9)
        ax.set_xlabel("glimpses × depth")
        lo, hi = sub["mean"].min(), sub["mean"].max()
        pad = (hi - lo) * 0.6 + (1.0 if metric == "top1" else 0.005)
        ax.set_ylim(lo - pad, hi + pad * 0.5)
    axs[0].set_ylabel(METRICS[metric])
    fig.legend(loc="upper center", ncol=min(len(runs), 3), fontsize=7, bbox_to_anchor=(0.5, 1.08))
    save(fig, out, f"{tag}_budget_{metric}")
    return df


def position_fit(r: Run, metric: str, n: int, n_boot: int = 200):
    """metric(schedule) ~ b0 + sum_t b_t * K_t/4 over all n-glimpse schedules with K in
    {4,8,12,16}; b_t = gain from 4 more blocks at glimpse t. Bootstrap over images."""
    keys = [S.key(s) for s in S.pos4() if len(s) == n and r.has(s)]
    if len(keys) < n + 2:
        return None
    X = np.c_[np.ones(len(keys)), np.array([schedule(k) for k in keys]) / 4.0]
    M = np.stack([r.v(k, metric) for k in keys])
    beta, *_ = np.linalg.lstsq(X, M.mean(1), rcond=None)
    pred = X @ beta
    y = M.mean(1)
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, M.shape[1], M.shape[1])
        bs.append(np.linalg.lstsq(X, M[:, idx].mean(1), rcond=None)[0])
    bs = np.array(bs)
    return beta[1:], bs[:, 1:].std(0), r2


def fig_position(runs: list[Run], metric: str, out: Path, tag: str) -> pd.DataFrame:
    rows = []
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True, gridspec_kw=dict(width_ratios=(2, 3, 4)))
    for ax, n in zip(axs, (2, 3, 4)):
        w = 0.8 / len(runs)
        for i, r in enumerate(runs):
            f = position_fit(r, metric, n)
            if f is None:
                continue
            b, se, r2 = f
            x = np.arange(n) + (i - (len(runs) - 1) / 2) * w
            ax.bar(x, b, w * 0.9, yerr=se, color=ARM_COLOR.get(r.arm, GRAY), error_kw=dict(lw=0.8, ecolor=TEXT2),
                   label=r.label() if n == 2 else None)
            for t in range(n):
                rows.append(dict(model=r.label(), arm=r.arm, step=r.step, glimpses=n, position=t + 1,
                                 gain_per_4_blocks=b[t], se=se[t], r2=r2))
        ax.set_xticks(range(n), [f"#{t + 1}" for t in range(n)])
        ax.set_xlabel("glimpse that gets the extra depth")
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_title(f"{n} glimpses ({4 ** n} schedules)", fontsize=9)
    axs[0].set_ylabel(f"{METRICS[metric]}\ngain from +4 blocks at that glimpse")
    fig.legend(loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.14))
    fig.suptitle("Linear fit over every schedule with K ∈ {4,8,12,16}: value of 4 more blocks at each glimpse",
                 fontsize=9, color=TEXT2, y=0.99)
    save(fig, out, f"{tag}_position_{metric}")
    return pd.DataFrame(rows)


def fig_ranking(runs: list[Run], metric: str, budget: int, out: Path, tag: str):
    """All 4-glimpse schedules over {4,8,12,16} with this budget, as a delta to the flat one."""
    flat = S.key((budget // 4,) * 4)
    keys = [S.key(s) for s in S.pos4() if len(s) == 4 and sum(s) == budget]
    keys = [k for k in keys if all(r.has(k) for r in runs)]
    if not keys or not all(r.has(flat) for r in runs):
        return None
    order = sorted(keys, key=lambda k: np.mean([r.dse(k, flat, metric)[0] for r in runs]))
    fig, ax = plt.subplots(figsize=(6.2, 0.2 * len(order) + 1.2))
    off = np.linspace(-0.27, 0.27, len(runs))
    rows = []
    for i, r in enumerate(runs):
        d = [r.dse(k, flat, metric) for k in order]
        ax.errorbar([x[0] for x in d], np.arange(len(order)) + off[i], xerr=[x[1] for x in d], fmt="o", ms=3.5,
                    color=ARM_COLOR.get(r.arm, GRAY), elinewidth=0.8, label=r.label())
        rows += [dict(model=r.label(), arm=r.arm, budget=budget, schedule=k, delta_vs_flat=x[0], se=x[1])
                 for k, x in zip(order, d)]
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_yticks(range(len(order)), order, fontsize=7)
    ax.set_xlabel(f"{METRICS[metric]} − flat {flat}  (paired ± SE)")
    ax.set_title(f"Where to put the depth: all 4-glimpse schedules with {budget} blocks", fontsize=9)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.06 - 1.0 / len(order)), ncol=2)
    save(fig, out, f"{tag}_ranking_B{budget}_{metric}")
    return pd.DataFrame(rows)


def fig_shapes(runs: list[Run], metric: str, out: Path, tag: str) -> pd.DataFrame:
    tbl = S.shape_table()
    ns = (3, 4, 5, 6, 8)
    rows = []
    fig, axs = plt.subplots(len(runs), 3, figsize=(10.5, 2.5 * len(runs)), squeeze=False)
    lim = 1e-9
    data = {}
    for r in runs:
        for b in S.BUDGETS:
            M = np.full((len(S.SHAPES), len(ns)), np.nan)
            for j, n in enumerate(ns):
                flat = tbl.get(("flat", n, b))
                if flat is None or not r.has(flat):
                    continue
                for i, sh in enumerate(S.SHAPES):
                    s = tbl.get((sh, n, b))
                    if s is not None and r.has(s) and (sh == "flat" or s != flat):
                        d, se = r.dse(s, flat, metric)
                        M[i, j] = d
                        rows.append(dict(model=r.label(), arm=r.arm, budget=b, glimpses=n, shape=sh,
                                         schedule=S.key(s), mean=r.mean(s, metric), delta_vs_flat=d, se=se))
            data[(r.label(), b)] = M
    scale = 1.0 if metric == "top1" else 100.0  # cells and colour bar in the same units
    vals = np.concatenate([m.ravel() for m in data.values()]) * scale
    lim = max(lim, np.nanpercentile(np.abs(vals), 95))  # one extreme cell must not wash out the rest
    norm = TwoSlopeNorm(0, -lim, lim)
    for i, r in enumerate(runs):
        for j, b in enumerate(S.BUDGETS):
            ax = axs[i][j]
            M = data[(r.label(), b)]
            im = ax.imshow(M * scale, cmap=DIVERGE.reversed(), norm=norm, aspect="auto")
            for a in range(M.shape[0]):
                for c in range(M.shape[1]):
                    if np.isfinite(M[a, c]):
                        ax.text(c, a, f"{M[a, c] * scale:+.1f}",
                                ha="center", va="center", fontsize=6.5, color=TEXT)
            ax.set_xticks(range(len(ns)), ns)
            ax.set_yticks(range(len(S.SHAPES)), S.SHAPES if j == 0 else [])
            ax.grid(False)
            if i == 0:
                ax.set_title(f"budget {b} blocks", fontsize=9)
            if i == len(runs) - 1:
                ax.set_xlabel("glimpses")
            if j == 0:
                ax.set_ylabel(r.label(), fontsize=7)
    cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.02, extend="both")
    cb.set_label(f"{METRICS[metric]} − flat" + ("" if metric == "top1" else " (×100)"))
    fig.suptitle("Shape of the depth profile vs flat, same glimpses and budget (blue = better than flat)",
                 fontsize=9, color=TEXT2)
    save(fig, out, f"{tag}_shapes_{metric}")
    return pd.DataFrame(rows)


def fig_mixed_penalty(runs: list[Run], metric: str, out: Path, tag: str) -> pd.DataFrame:
    """Every 4-glimpse mixed schedule vs the flat one of the same budget: does training with a
    K per glimpse make mixed schedules work?"""
    rows = []
    for r in runs:
        for b in (32, 40, 48, 56):
            if b % 4:
                continue
            flat = S.key((b // 4,) * 4)
            if not r.has(flat):
                continue
            for s in S.pos4():
                if len(s) == 4 and sum(s) == b and len(set(s)) > 1 and r.has(s):
                    d, se = r.dse(s, flat, metric)
                    rows.append(dict(model=r.label(), arm=r.arm, budget=b, schedule=S.key(s),
                                     delta_vs_flat=d, se=se))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    bs = sorted(df.budget.unique())
    fig, axs = plt.subplots(1, len(bs), figsize=(3.2 * len(bs), 3.4), sharey=True)
    for ax, b in zip(np.atleast_1d(axs), bs):
        for i, r in enumerate(runs):
            v = df[(df.budget == b) & (df.model == r.label())].delta_vs_flat.values
            if not len(v):
                continue
            jit = np.random.default_rng(i).uniform(-0.15, 0.15, len(v))
            ax.scatter(i + jit, v, s=9, color=ARM_COLOR.get(r.arm, GRAY), alpha=0.7, lw=0)
            ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=TEXT, lw=1.5)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks(range(len(runs)), [r.arm for r in runs], rotation=30, ha="right", fontsize=7)
        ax.set_title(f"{b} blocks over 4 glimpses (flat = {b // 4}×4)", fontsize=8.5)
    np.atleast_1d(axs)[0].set_ylabel(f"{METRICS[metric]}: mixed − flat")
    fig.suptitle("Each dot = one mixed 4-glimpse schedule (K ∈ {4,8,12,16}); bar = median", fontsize=9,
                 color=TEXT2)
    save(fig, out, f"{tag}_mixed_vs_flat_{metric}")
    return df


def fig_early_exit(runs: list[Run], out: Path, tag: str) -> pd.DataFrame:
    """Per image: stop adding glimpses once the probe's confidence passes a threshold."""
    rows = []
    n = len(runs)
    fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 3.4), sharey=True, squeeze=False)
    for ax, r in zip(axs[0], runs):
        xs, ys = envelope([(cost(k), r.mean(k, "top1")) for k in r.keys if len(set(schedule(k))) == 1])
        ax.step(xs, ys, where="post", color=GRAY, lw=1.2, label="fixed schedules (best, uniform)")
        for c, K in zip((SLOT[0], SLOT[1], SLOT[2]), (8, 12, 16)):
            ks = uniform_keys(r, K)
            if len(ks) < S.NMAX:
                continue
            conf = np.stack([r.v(k, "conf") for k in ks])  # [n, N]
            corr = np.stack([r.v(k, "top1") for k in ks])
            pts = []
            for tau in np.r_[np.linspace(0.05, 0.95, 37), 1.01]:
                hit = conf >= tau
                stop = np.where(hit.any(0), hit.argmax(0), S.NMAX - 1)
                acc = corr[stop, np.arange(r.N)].mean()
                blocks = ((stop + 1) * K).mean()
                pts.append((blocks, acc))
                rows.append(dict(model=r.label(), arm=r.arm, K=K, threshold=tau, mean_blocks=blocks,
                                 mean_glimpses=(stop + 1).mean(), top1=acc))
            pts = sorted(pts)
            ax.plot(*zip(*pts), color=c, lw=1.6, label=f"stop when confident, K={K}")
        ax.set_title(r.label(), fontsize=8.5)
        ax.set_xlabel("mean blocks per image")
        ax.set_xlim(0, 165)
    axs[0][0].set_ylabel(METRICS["top1"])
    axs[0][-1].legend(fontsize=6.5, loc="lower right")
    fig.suptitle("Adaptive glimpse count: stop when the probe's max softmax ≥ threshold (else 10 glimpses)",
                 fontsize=9, color=TEXT2)
    save(fig, out, f"{tag}_early_exit")
    return pd.DataFrame(rows)


def fig_decision(runs: list[Run], metric: str, out: Path, tag: str):
    """At every uniform (n, K): is the next block better spent on one more glimpse (cost K) or on
    4 more depth in every glimpse (cost 4n)? Gain per block, glimpse minus depth."""
    n = len(runs)
    fig, axs = plt.subplots(1, n, figsize=(3.3 * n, 3.5), squeeze=False)
    Ks = list(range(S.KMIN, S.KMAX - 3))
    ns = list(range(1, S.NMAX))
    mats = []
    for r in runs:
        M = np.full((len(ns), len(Ks)), np.nan)
        for i, g in enumerate(ns):
            for j, K in enumerate(Ks):
                a, more_g, more_k = (K,) * g, (K,) * (g + 1), (K + 4,) * g
                if r.has(a) and r.has(more_g) and r.has(more_k):
                    base = r.mean(a, metric)
                    M[i, j] = (r.mean(more_g, metric) - base) / K - (r.mean(more_k, metric) - base) / (4 * g)
        mats.append(M)
    lim = np.nanpercentile(np.abs(np.concatenate([m.ravel() for m in mats])), 95)
    norm = TwoSlopeNorm(0, -lim, lim)
    for ax, r, M in zip(axs[0], runs, mats):
        im = ax.imshow(M, origin="lower", cmap=DIVERGE.reversed(), norm=norm, aspect="auto")
        ax.set_xticks(range(len(Ks)), Ks, fontsize=6.5)
        ax.set_yticks(range(len(ns)), ns)
        ax.set_xlabel("depth K per glimpse (now)")
        ax.set_title(r.label(), fontsize=8.5)
        ax.grid(False)
    axs[0][0].set_ylabel("glimpses (now)")
    cb = fig.colorbar(im, ax=axs[0].tolist(), shrink=0.8, pad=0.02)
    cb.set_label("per-block gain: +1 glimpse − (+4 depth)")
    fig.suptitle(f"{METRICS[metric]}: blue = the next blocks are better spent on another glimpse, "
                 "red = on more depth", fontsize=9, color=TEXT2)
    save(fig, out, f"{tag}_glimpse_or_depth_{metric}")


# ---------------------------------------------------------------- main
def md_table(df: pd.DataFrame, cols: list[str], floatfmt: str = ".4f") -> str:
    if df.empty:
        return "(no data)\n"
    d = df[cols].copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else format(x, floatfmt))
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(map(str, row)) + " |\n" for row in d.values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    raw = sorted((a.out / "raw").glob("*.npz"))
    runs = [Run(p) for p in raw if not p.name.endswith(".tmp.npz")]
    rep = a.out / "report"
    F, T = rep / "figures", rep / "tables"
    T.mkdir(parents=True, exist_ok=True)
    c2f = [r for r in runs if r.policy == "c2f"]
    matched_step = min((r.step for r in c2f if r.arm in ARMS), default=None)
    main_runs = sorted([r for r in c2f if r.arm in ARMS and r.step == matched_step], key=lambda r: ARMS.index(r.arm))
    latest = {}
    for r in c2f:
        if r.arm in ARMS and (r.arm not in latest or r.step > latest[r.arm].step):
            latest[r.arm] = r
    late_runs = [latest[k] for k in ARMS if k in latest and latest[k].step != matched_step]
    refs = [r for r in c2f if r.arm not in ARMS and r.step == matched_step]
    rnd = sorted([r for r in runs if r.policy == "random" and r.arm in ARMS], key=lambda r: ARMS.index(r.arm))
    rall = sorted([r for r in runs if r.policy == "randall" and r.arm in ARMS], key=lambda r: ARMS.index(r.arm))
    print("main:", [r.label() for r in main_runs], "| latest:", [r.label() for r in late_runs],
          "| refs:", [r.label() for r in refs], "| random:", [r.label() for r in rnd])

    md = ["# Glimpse × depth budget study\n",
          f"Images: {main_runs[0].N if main_runs else '?'} IN1k-val images (fixed subset), glimpses "
          "coarse-to-fine (full scene, then the 4 quadrants in random order, then sub-quadrants) unless "
          "marked random. Score of the LAST glimpse. ± = standard error over images (paired for "
          "differences). Teacher (DINOv3 ViT-B) top-1 on these images: "
          f"{main_runs[0].teacher_top1:.1f} %.\n" if main_runs else "",
          "Cost = total blocks = sum of K over glimpses; inference time is close to proportional to it.\n"]

    tables = {}
    for metric in ("top1", "cls_cos", "scene_cos"):
        if main_runs:
            fig_frontier(main_runs, metric, F, "A")
            fig_heatmap(main_runs, metric, F, "B")
            fig_envelopes(main_runs + refs, metric, F, f"C_compare_uniform_{metric}",
                          "Best uniform schedule for each budget (same images, same step)", allkeys=False)
            fig_envelopes(main_runs, metric, F, f"C_compare_any_{metric}",
                          "Best of ALL measured schedules (uniform + mixed) for each budget", allkeys=True)
            tables[f"budget_{metric}"] = fig_budget_bars(main_runs, metric, F, "D")
            tables[f"position_{metric}"] = fig_position(main_runs, metric, F, "E")
            for b in (32, 48):
                df = fig_ranking(main_runs, metric, b, F, "F")
                if df is not None:
                    tables[f"ranking_B{b}_{metric}"] = df
            tables[f"shapes_{metric}"] = fig_shapes(main_runs, metric, F, "G")
            tables[f"mixed_vs_flat_{metric}"] = fig_mixed_penalty(main_runs, metric, F, "H")
            fig_decision(main_runs, metric, F, "J")
        if rnd and main_runs:
            pairs = [r for r in main_runs if any(x.arm == r.arm for x in rnd)]
            fig, ax = plt.subplots(figsize=(6.4, 4.0))
            for r in pairs:
                other = next(x for x in rnd if x.arm == r.arm)
                for rr, ls, tag in ((r, "-", "coarse-to-fine"), (other, ":", "random")):
                    xs, ys = envelope([(cost(k), rr.mean(k, metric)) for k in rr.keys if len(set(schedule(k))) == 1])
                    ax.step(xs, ys, where="post", color=ARM_COLOR[r.arm], ls=ls,
                            label=f"{r.arm}, {tag}")
            ax.set_xlabel("total blocks")
            ax.set_ylabel(METRICS[metric])
            ax.set_xlim(0, 165)
            ax.set_title("Glimpse locations: coarse-to-fine (solid) vs random (dotted), best uniform schedule",
                         fontsize=8.5)
            ax.legend(fontsize=6.5, ncol=2, loc="lower right")
            save(fig, F, f"K_viewpoints_{metric}")
            fig_frontier(rnd, metric, F, "K_random")
        if late_runs:
            pair = [r for r in main_runs if r.arm in latest] + late_runs
            fig_envelopes(sorted(pair, key=lambda r: (ARMS.index(r.arm), r.step)), metric, F,
                          f"L_progress_uniform_{metric}", "Matched step vs each model's latest checkpoint "
                          "(best uniform schedule)", allkeys=False)
            fig_frontier(late_runs, metric, F, "L_latest")
            tables[f"budget_latest_{metric}"] = budget_table(late_runs, metric)
            tables[f"position_latest_{metric}"] = pd.concat(
                [pd.DataFrame([dict(model=r.label(), glimpses=n, position=t + 1, gain_per_4_blocks=f[0][t],
                                    se=f[1][t], r2=f[2]) for t in range(n)])
                 for r in late_runs for n in (2, 3, 4) if (f := position_fit(r, metric, n)) is not None])
        if rall:  # control: first glimpse NOT the full scene
            tables[f"position_allrandom_{metric}"] = fig_position(rall, metric, F, "M_allrandom")
            fig_frontier(rall, metric, F, "M_allrandom")
            df = fig_ranking(rall, metric, 48, F, "M_allrandom")
            if df is not None:
                tables[f"ranking_allrandom_B48_{metric}"] = df
    if main_runs:
        tables["early_exit"] = fig_early_exit(main_runs, F, "I")

    # long-format dump of every schedule mean, for your own plots
    rows = []
    for r in runs:
        for k in r.keys:
            rows.append(dict(model=r.arm, step=r.step, policy=r.policy, schedule=k, glimpses=len(schedule(k)),
                             blocks=cost(k), top1=r.mean(k, "top1"), top1_se=r.se(k, "top1"),
                             cls_cos=r.mean(k, "cls_cos"), scene_cos=r.mean(k, "scene_cos"),
                             conf=r.mean(k, "conf")))
    pd.DataFrame(rows).to_csv(T / "all_schedules.csv", index=False)
    for name, df in tables.items():
        df.to_csv(T / f"{name}.csv", index=False)

    # ---- report.md
    for metric in ("top1", "cls_cos"):
        md.append(f"\n## Budget table, {METRICS[metric]}\n")
        df = tables.get(f"budget_{metric}", pd.DataFrame())
        if not df.empty:
            md.append(md_table(df, ["arm", "budget", "kind", "schedule", "mean", "se", "delta_vs_best_uniform"],
                               ".2f" if metric == "top1" else ".4f"))
        for t, what in (("position", "coarse-to-fine"), ("position_allrandom", "all glimpses random")):
            df = tables.get(f"{t}_{metric}", pd.DataFrame())
            if not df.empty:
                md.append(f"\n## Value of depth by glimpse position ({what}), {METRICS[metric]}, gain per +4 blocks\n")
                md.append(md_table(df, ["arm", "glimpses", "position", "gain_per_4_blocks", "se", "r2"],
                                   ".2f" if metric == "top1" else ".4f"))
        df = tables.get(f"mixed_vs_flat_{metric}", pd.DataFrame())
        if not df.empty:
            g = df.groupby(["arm", "budget"]).delta_vs_flat.agg(["median", "mean", "min", "max", "count"]).reset_index()
            md.append(f"\n## Mixed vs flat 4-glimpse schedules, {METRICS[metric]}\n")
            md.append(md_table(g, list(g.columns), ".2f" if metric == "top1" else ".4f"))
    md.append("\n## Figures\n")
    md += [f"* `figures/{p.name}`\n" for p in sorted(F.glob("*.png"))]
    (rep / "report.md").write_text("".join(md))
    print("wrote", rep)


if __name__ == "__main__":
    main()

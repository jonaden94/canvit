"""Common scoring for the comparison of search models with people on COCO-Search18 (row 42).

The rules are in ``canvit_claude/canvit/human_eval_compare/PROTOCOL.md``. This module reads every method's output in one
format: Haoze's trial records (``scanpath_eval/eval_pipeline.py``: ``write_conditional_trial_npz`` for teacher-forced
maps, ``write_trial_npz`` for free-running scanpaths), as folders of ``.npz`` or packed ``.tar``. It returns tidy
tables: one row per person x fixation (test A) or per scanpath x saccade (test B). The notebook and the figures read
only these tables.

Haoze's code is the reference and is not imported here. Where a step follows it, the docstring names his function.
His settings (resize, calibrator, folds) can be passed in, so ``canvit_claude/canvit/human_eval_compare/scoring``
can reproduce his rows.

    python -m canvit.scanpath.compare a --fixations F.json --condition TP --model ivsn:noban:score=DIR ... --out A.parquet
    python -m canvit.scanpath.compare b --fixations F.json --condition TP --model hat:ownstop=DIR ... --out B.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import tarfile
import zipfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, zoom
from scipy.special import logsumexp

IMAGE_SIZE = (1680, 1050)  # (W, H) of the COCO-Search18 displays
PPD = 31.1  # pixels per degree of those displays (as canvit.scanpath.online)
GRID = (40, 64)  # calibration / IG grid (rows, cols)
GRID_CHECK = (20, 32)  # second grid: the order of the methods is checked on it
CELL_GRID = (20, 32)  # our hit rule: the 52.5-px cell of the fixation overlaps the box
FOLDS = 5
KINDS = ("logit", "prob", "score")  # what a model's map holds, see calibration_input
EPS = 1e-12  # floor of the centre-bias densities (Haoze's leave_one_group_out_baseline)
HUMAN_BANDWIDTHS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # people row: KDE sigma in grid cells (Haoze's grid)
HUMAN_MIX = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)  # people row: weight of the centre bias (Haoze's grid)


# ---------------------------------------------------------------------------------------------------------- loading


def iter_records(src: str | Path) -> Iterator[dict]:
    """Every ``.npz`` trial record in a folder, a ``.tar`` (or ``.tar:PREFIX``, members under PREFIX/, e.g. HAT's
    ``hat_TP_tf.tar:hat_TP_tf/noior``), or a ``.zip:PREFIX`` (e.g. c1's exports ``<name>_<cue>_greedy.zip:TP``),
    read in memory, sorted by name."""
    if ".zip:" in str(src):
        path, prefix = str(src).split(".zip:")
        with zipfile.ZipFile(path + ".zip") as zf:
            for n in sorted(n for n in zf.namelist() if n.startswith(prefix + "/") and n.endswith(".npz")):
                with np.load(io.BytesIO(zf.read(n))) as z:
                    yield {k: z[k] for k in z.files}
        return
    src = Path(src)
    if src.is_dir():
        for p in sorted(src.glob("*.npz")):
            with np.load(p) as z:
                yield {k: z[k] for k in z.files}
        return
    prefix = ""
    if ".tar:" in str(src):
        src, prefix = str(src).split(".tar:")
        src, prefix = src + ".tar", prefix.rstrip("/") + "/"
    with tarfile.open(src) as tar:
        members = sorted((m for m in tar.getmembers() if m.name.endswith(".npz") and m.name.startswith(prefix)),
                         key=lambda m: m.name)
        for m in members:
            with np.load(io.BytesIO(tar.extractfile(m).read())) as z:
                yield {k: z[k] for k in z.files}


def trial_key(rec: dict) -> tuple[str, str]:
    """(target, picture file name): the trial (as Haoze's ``_trial_key``)."""
    return str(rec["target_category"]), os.path.basename(str(rec["image_path"]))


def load_people(fixations_json: str | Path, image_size=IMAGE_SIZE) -> dict:
    """{(target, picture): {"xy": [(L, 2) normalised, per person in file order], "subject", "bbox" (NaN in TA), "correct"}}."""
    out: dict = {}
    for e in json.load(open(fixations_json)):
        t = out.setdefault((e["task"], e["name"]), {"xy": [], "subject": [], "bbox": np.asarray(e.get("bbox", [np.nan] * 4), float),
                                                    "correct": []})
        t["xy"].append(np.stack([np.asarray(e["X"], np.float32) / image_size[0],
                                 np.asarray(e["Y"], np.float32) / image_size[1]], 1))
        t["subject"].append(int(e["subject"]))
        t["correct"].append(int(e.get("correct", 1)))
    return out


def picture_folds(pictures, n: int = FOLDS, seed: int = 0) -> dict[str, int]:
    """One fixed picture -> fold map (PROTOCOL Test A 4): the sorted picture names, permuted with ``seed``, taken
    modulo ``n``. The same for every method of a condition, so paired differences share their folds; a picture with
    two targets stays in one fold."""
    names = sorted(set(pictures))
    perm = np.random.default_rng(seed).permutation(len(names))
    return {name: int(perm[i] % n) for i, name in enumerate(names)}


def _pixels(xy: np.ndarray, size) -> np.ndarray:
    """Normalised (x, y) -> integer (col, row) on a grid of ``size`` = (W, H): truncation with a 1e-3 guard and
    clipping, as pysaliency / Haoze's ``fixations_to_pixels``."""
    size = np.asarray(size, float)
    px = np.floor(np.clip(np.asarray(xy, float), 0, 1) * size + 1e-3).astype(int)
    return np.clip(px, 0, size.astype(int) - 1)


def flatten_conditional(src, people: dict | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Rows of every scored fixation (person s, k >= 1) of a folder of conditional records, and their maps at the
    method's native resolution [N, h, w] (float32). ``people``: if given, each record's ``human_xy`` must equal
    those scanpaths (padded), as Haoze's scorer checks."""
    rows, maps = [], []
    for rec in iter_records(src):
        key = trial_key(rec)
        hxy, hm = rec["human_xy"], rec["heatmaps"]
        if people is not None:
            p = people.get(key)
            if p is None:
                raise KeyError(f"{key}: no people in the fixation file")
            T = hxy.shape[1]
            pad = np.full((len(p["xy"]), T, 2), -1.0, np.float32)
            for s, xy in enumerate(p["xy"]):
                pad[s, :min(T, len(xy))] = xy[:T]
            if pad.shape != hxy.shape or not np.allclose(pad, hxy, atol=1e-5):
                raise ValueError(f"{key}: the record's human_xy are not the people of the fixation file")
        valid = hxy[..., 0] != -1  # [S, T]
        n_left = valid.sum(0)  # people with fixation k on this trial
        subj = rec.get("subject_ids", np.arange(len(hxy)))
        bbox = np.asarray(rec["bbox"], float)
        for s in range(hxy.shape[0]):
            hit = _in_box(hxy[s] * IMAGE_SIZE, bbox) & valid[s]
            for k in range(1, hxy.shape[1]):
                if valid[s, k]:
                    rows.append((key[1], key[0], int(subj[s]), s, k, int(n_left[k]), float(hxy[s, k, 0]),
                                 float(hxy[s, k, 1]), float(hxy[s, k - 1, 0]), float(hxy[s, k - 1, 1]),
                                 bool(hit[:k].any()), *bbox))
                    maps.append(hm[s, k])
    df = pd.DataFrame(rows, columns=["picture", "target", "person", "person_idx", "k", "n_people_k", "x", "y",
                                     "x_prev", "y_prev",
                                     "person_hit_before", "bx", "by", "bw", "bh"])
    return df, np.stack(maps).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------- maps


def _area_matrix(n_in: int, n_out: int) -> np.ndarray:
    """[n_out, n_in] area-averaging weights for shrinking one axis (as Haoze's ``_area_matrix``)."""
    e_in, e_out = np.linspace(0, 1, n_in + 1), np.linspace(0, 1, n_out + 1)
    lo = np.maximum(e_out[:-1, None], e_in[None, :-1])
    hi = np.minimum(e_out[1:, None], e_in[None, 1:])
    return np.clip(hi - lo, 0, None) * n_out


def resize(maps: np.ndarray, shape: tuple[int, int], centred: bool = True) -> np.ndarray:
    """[N, h, w] -> [N, *shape]. A shrinking axis is area-averaged; an enlarging axis is bilinear. ``centred``: the
    enlargement keeps cell centres in place (``grid_mode``). False is Haoze's ``_resize_heatmaps``, whose
    ``zoom(order=1)`` aligns the outermost cells and pushes the map outward by up to half an output cell (c2,
    2026-12-16)."""
    n, h, w = maps.shape
    H, W = shape
    out = np.asarray(maps, np.float64)
    if H < h:
        out, h = np.einsum("ih,nhw->niw", _area_matrix(h, H), out), H
    if W < w:
        out, w = np.einsum("jw,nhw->nhj", _area_matrix(w, W), out), W
    if (h, w) != (H, W):
        out = zoom(out, (1, H / h, W / w), order=1, mode="nearest", grid_mode=centred)
    return out


def upsample(m: np.ndarray, size=IMAGE_SIZE, centred: bool = True) -> np.ndarray:
    """One map to the full picture resolution, bilinear (pysaliency's ``ResizingScanpathModel``, Haoze's
    ``upsample_map``; ``centred`` keeps cell centres in place)."""
    W, H = size
    m = np.asarray(m, np.float64)
    if m.shape == (H, W):
        return m
    return zoom(m, (H / m.shape[0], W / m.shape[1]), order=1, mode="nearest", grid_mode=centred)


def _finite_below(m: np.ndarray) -> np.ndarray:
    """A map with every non-finite cell (a ban as -inf) set just below the map's lowest finite value, so ranks hold."""
    m = np.asarray(m, np.float64)
    bad = ~np.isfinite(m)
    if bad.any():
        m = m.copy()
        m[bad] = m[~bad].min() - 1.0
    return m


def calibration_input(maps: np.ndarray, kind: str) -> np.ndarray:
    """The own-max form (dropped by Jonathan 2026-12-16, not used by test_a; kept for calib/ban_floor.py):
    'logit' (scores before a softmax, or log densities): x = m - max(m); 'prob' (a probability or density map):
    x = log m - max(log m); 'score' (non-negative scores, e.g. IVSN, SemBA): as they are. Banned cells may be -inf."""
    m = np.asarray(maps, np.float64)
    if kind == "score":
        return m
    if kind == "prob":
        with np.errstate(divide="ignore"):
            m = np.log(np.maximum(m, 0.0))
    elif kind != "logit":
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    mx = np.max(np.where(np.isfinite(m), m, -np.inf), axis=(1, 2), keepdims=True)
    return m - mx


def ban_floor(x: np.ndarray) -> float:
    """The lowest finite calibration input over a method's maps WITHOUT the ban. Banned cells of the same method get
    this value (canvit_manager 2026-12-16: they land at the bottom, as the zeros of raw score maps do, and a single
    extreme value cannot stretch the global 0..1 rescaling)."""
    return float(x[np.isfinite(x)].min())


def uncalibrated_log_probs(maps: np.ndarray, kind: str) -> np.ndarray | None:
    """log p per cell of the map itself (Haoze's 'softmax' for 'logit', 'normalize' for 'prob'); None for 'score'
    maps, whose values are not a distribution (PROTOCOL Test A 2)."""
    m = np.asarray(maps, np.float64)
    if kind == "logit":
        return m - logsumexp(m, axis=(1, 2), keepdims=True)
    if kind == "prob":
        with np.errstate(divide="ignore"):
            return np.log(m) - np.log(m.sum((1, 2), keepdims=True))
    return None


# ---------------------------------------------------------------------------------------------------------- centre bias


def _grid_hist(xy: np.ndarray, shape) -> np.ndarray:
    h = np.zeros(shape)
    px = _pixels(xy, (shape[1], shape[0]))
    np.add.at(h, (px[:, 1], px[:, 0]), 1.0)
    return h


def centre_bias_loo(people: dict, shape=GRID, bandwidth: float | None = None) -> dict[str, np.ndarray]:
    """{picture: [H, W] density}: a Gaussian-blurred histogram of every fixation k >= 1 of the condition's people on
    OTHER pictures (PROTOCOL Test A 3; Haoze's ``fit_loo_center_bias_baselines``: sigma 0.05 * min(shape),
    mode 'nearest', floor 1e-12)."""
    bandwidth = 0.05 * min(shape) if bandwidth is None else bandwidth
    per = defaultdict(lambda: np.zeros(shape))
    for (_, pic), t in people.items():
        for xy in t["xy"]:
            if len(xy) > 1:
                per[pic] += _grid_hist(xy[1:], shape)
    total = sum(per.values())
    out = {}
    for pic, h in per.items():
        b = np.clip(gaussian_filter(total - h, bandwidth, mode="nearest"), EPS, None)
        out[pic] = b / b.sum()
    return out


# ---------------------------------------------------------------------------------------------------------- calibration


def fit_ours(x_fit: np.ndarray, rc_fit: np.ndarray, group_fit: np.ndarray, x_score: np.ndarray,
             device: str = "cpu", *, maxiter: int = 1000, init_seed: int | None = None, return_info: bool = False,
             num_nonlinearity: int = 20):
    """Our calibration (canvit.scanpath.online.fit_calibration: pysaliency's family, SLSQP, each group weighs one;
    the initial blur pysaliency's 20 px in cells), fitted on (x_fit, rc_fit) and applied to x_score: log p [N, H, W].
    ``device``: where the maps live during the fit (SLSQP itself runs on the CPU); 'cuda' only in the main process.
    ``maxiter``, ``init_seed``, ``num_nonlinearity``: see fit_calibration. ``return_info``: return (log p, fit_info)
    (SLSQP's nit, status (9 = stopped at maxiter), success, fun, message)."""
    import torch

    from canvit.scanpath.online import calibrated_log_probs, fit_calibration
    torch.set_num_threads(1)
    blur = 20.0 * x_fit.shape[2] / IMAGE_SIZE[0]
    _, g = np.unique(group_fit, return_inverse=True)
    smp, lo, hi = fit_calibration(torch.from_numpy(x_fit).float().to(device), torch.from_numpy(rc_fit).long().to(device),
                                  torch.from_numpy(g).to(device), blur_cells=blur, maxiter=maxiter, init_seed=init_seed,
                                  num_nonlinearity=num_nonlinearity)
    out = np.concatenate([calibrated_log_probs(smp, lo, hi, torch.from_numpy(c).float().to(device)).double().cpu().numpy()
                          for c in np.array_split(x_score, max(1, len(x_score) // 2048))])
    return (out, smp.fit_info) if return_info else out


def fit_ours_info(x_fit, rc_fit, group_fit, x_score, init_seed: int | None = None):
    """fit_ours returning (log p, fit_info): test_a's default, so every fit's SLSQP status lands in the table.
    ``init_seed``: a random start (bind it with functools.partial for test_a's fit_fn)."""
    return fit_ours(x_fit, rc_fit, group_fit, x_score, init_seed=init_seed, return_info=True)


def fit_ours_cuda(x_fit, rc_fit, group_fit, x_score):
    """fit_ours with the maps on the GPU (test_a(..., fit_fn=fit_ours_cuda, fit_procs=1))."""
    return fit_ours(x_fit, rc_fit, group_fit, x_score, device="cuda", return_info=True)


FORMS = ("std", "rank-fix")  # calibration input forms of test_a (PROTOCOL Test A 4; calib/README.md, 2026-12-16)


def rank_fix(x_fit: np.ndarray, rc_fit: np.ndarray, x: np.ndarray, n_points: int = 20) -> np.ndarray:
    """The 'rank-fix' input form, fitted on (x_fit, rc_fit) and applied to x: each value -> its quantile among all
    cells of the fitting maps (global, not per map), then a piecewise-linear remap so that the calibrator's
    ``n_points`` (20) equally spaced curve points fall on n/2 quantiles of all cells and n/2 quantiles of the values at
    the fixations (both in rank space). Unchanged by any monotone change of all values together (calib/README.md, last
    section). ``n_points`` must equal the calibrator's num_nonlinearity."""
    assert n_points % 2 == 0, n_points
    half = n_points // 2
    srt = np.sort(np.asarray(x_fit, np.float64).ravel())

    def rank(v):
        return np.searchsorted(srt, v, side="right") / len(srt)

    pts = np.sort(np.concatenate([np.linspace(0, 1, half), np.quantile(rank(at_cells(x_fit, rc_fit)),
                                                                       np.linspace(0, 1, half))]))
    pts = np.maximum.accumulate(pts + np.arange(n_points) * 1e-9)  # strictly increasing
    pts = (pts - pts[0]) / (pts[-1] - pts[0])
    return np.interp(rank(x), pts, np.linspace(0, 1, n_points))


def fit_subsets(df: pd.DataFrame, n: int, seed: int = 0) -> dict[int, np.ndarray]:
    """Fold -> bool mask [N] of the n fixations the calibration for that held-out fold is fitted on, drawn from the
    rows outside the fold (canvit_manager 2026-12-17; scoring/README.md). Drawn from the row keys (target, picture,
    person position, k) with a keyed hash, so every method of a condition gets the same fixations whatever its row
    order; spread over trials in proportion to their rows (largest-remainder quotas, ties by trial name), at random
    within a trial. A fold with at most n training rows uses them all."""
    keys = (df.target + "/" + df.picture + "/" + df.person_idx.astype(str) + "/" + df.k.astype(str)).to_numpy()
    trial = (df.target + "/" + df.picture).to_numpy()
    fold = df.fold.to_numpy()
    out = {}
    for f in np.unique(fold):
        train = fold != f
        if train.sum() <= n:
            out[int(f)] = train
            continue
        u = np.array([int(hashlib.md5(f"{seed}/{f}/{k}".encode()).hexdigest()[:13], 16) for k in keys])
        ids, inv, cnt = np.unique(trial[train], return_inverse=True, return_counts=True)
        q = cnt * n / train.sum()
        take = np.floor(q).astype(int)
        rest = n - take.sum()
        order = np.lexsort((ids, -(q - take)))  # largest remainder first, ties by trial name
        take[order[:rest]] += 1
        rows = np.flatnonzero(train)
        mask = np.zeros(len(df), bool)
        for t in range(len(ids)):
            r = rows[inv == t]
            mask[r[np.argsort(u[r])[:take[t]]]] = True
        out[int(f)] = mask
    return out


_CAL: dict = {}  # filled before a pool forks: the workers read it, nothing is pickled


def _cal_job(a):
    key, fold = a
    c = _CAL[key]
    x, rc, group, fold_of = c["x"], c["rc"], c["group"], c["fold"]
    test = fold_of == fold
    if not test.any():
        return key, fold, test, None, None
    fit = c["fit_masks"][fold] if c.get("fit_masks") is not None else ~test
    if c["form"] == "rank-fix":
        x = rank_fix(x[fit], rc[fit], x).astype(np.float32)
    elif c["form"] != "std":
        raise ValueError(f"form must be one of {FORMS}, got {c['form']!r}")
    r = c["fit_fn"](x[fit], rc[fit], group[fit], x[test])
    lp, info = r if isinstance(r, tuple) else (r, None)
    return key, fold, test, lp.astype(np.float32), info


def calibrate_many(inputs: dict, *, procs: int = FOLDS, store: str | None = None, infos: dict | None = None) -> dict:
    """Cross-validated calibrated log densities of several inputs, all fits in one pool (input x fold): every fold's
    maps are transformed by a calibration fitted on the other folds (PROTOCOL Test A 4). ``inputs``: key -> dict(x
    [N, H, W] the values, rc [N, 2] the fixation's (row, col) on the grid, group [N] the averaging unit of the fit,
    fold [N], form (FORMS; fitted on the fitting rows only), fit_fn (returns log p, or (log p, fit_info)),
    fit_masks: fold -> rows to fit on (None: all rows outside the fold)). ``store``: a file every finished fit is
    appended to; fits found there are not redone. ``infos``: filled with (key, fold) -> fit_info (None if the fit_fn
    gave none, or for a fit stored before 2026-12-17). Returns key -> [N, H, W] log p."""
    done = []
    if store and os.path.exists(store):
        with open(store, "rb") as fh:
            while True:
                try:
                    r = pickle.load(fh)
                except (EOFError, pickle.UnpicklingError):
                    break  # a fit cut off while writing is redone
                done.append(tuple(r) + (None,) * (5 - len(r)))  # stores before 2026-12-17 hold no fit_info
    have = {(k, f) for k, f, *_ in done}
    _CAL.clear()
    _CAL.update(inputs)
    jobs = [(k, int(f)) for k, c in inputs.items() for f in np.unique(c["fold"]) if (k, int(f)) not in have]
    fh = open(store, "ab") if store else None
    try:
        if procs > 1 and len(jobs) > 1:
            with Pool(min(procs, len(jobs))) as pool:
                for r in pool.imap_unordered(_cal_job, jobs, chunksize=1):
                    done.append(r)
                    if fh:
                        pickle.dump(r, fh)
                        fh.flush()
        else:
            for j in jobs:
                r = _cal_job(j)
                done.append(r)
                if fh:
                    pickle.dump(r, fh)
                    fh.flush()
    finally:
        if fh:
            fh.close()
    out = {k: np.full(c["x"].shape, np.nan, np.float32) for k, c in inputs.items()}
    for k, f, test, lp, info in done:
        if lp is not None and k in out:
            out[k][test] = lp
            if infos is not None:
                infos[(k, int(f))] = info
    return out


def calibrate(x: np.ndarray, rc: np.ndarray, group: np.ndarray, fold: np.ndarray, *,
              fit_fn: Callable = fit_ours, form: str = "std", procs: int = FOLDS) -> np.ndarray:
    """calibrate_many for one input."""
    return calibrate_many({0: dict(x=x, rc=rc, group=group, fold=fold, form=form, fit_fn=fit_fn)}, procs=procs)[0]


# ---------------------------------------------------------------------------------------------------------- metrics


_FR: dict = {}


def _snap(full: np.ndarray) -> np.ndarray:
    """Values that differ by less than 1e-12 of the map's range made equal. Bilinear upsampling leaves ~1e-16
    noise on flat regions (a constant map comes out with 4 distinct values), which would break the ties of flat
    areas (banned cells, zeros) at random in the rank metrics. pysaliency / Haoze do not snap."""
    lo, rng = full.min(), np.ptp(full)
    if rng <= 1e-9 * max(np.abs(full).max(), 1e-300):  # a flat map up to the noise
        return np.zeros_like(full)
    return np.round((full - lo) / rng * 1e12)


def _nss(flat: np.ndarray, v: float, snap: bool) -> float:
    """z-score of v in the map (population std; a constant map only mean-subtracted, as pysaliency). ``snap``: a
    std below 1e-9 of the mean counts as constant (the upsampling noise of _snap)."""
    mu, sd = flat.mean(), flat.std()
    if sd == 0 or (snap and sd <= 1e-9 * max(abs(mu), 1e-300)):
        return 0.0 if snap else float(v - mu)
    return float((v - mu) / sd)


def _fr_job(idx: np.ndarray) -> np.ndarray:
    """[len(idx), 5] AUC, sAUC, NSS on the given map, NSS and AUC on the calibrated density, at full resolution."""
    maps, xy, pic, centred, logp = _FR["maps"], _FR["xy"], _FR["pic"], _FR["centred"], _FR.get("logp")
    snap = _snap if _FR["snap"] else (lambda a: a)
    W, H = IMAGE_SIZE
    px_all = _pixels(xy, IMAGE_SIZE)
    out = np.full((len(idx), 5), np.nan)
    for j, i in enumerate(idx):
        full = upsample(_finite_below(maps[i]), centred=centred)
        ranks = snap(full)
        pos = ranks[px_all[i, 1], px_all[i, 0]]
        flat = ranks.ravel()
        out[j, 0] = ((flat < pos).sum() + 0.5 * (flat == pos).sum()) / flat.size
        other = pic != pic[i]
        neg = ranks[px_all[other, 1], px_all[other, 0]]
        out[j, 1] = ((neg < pos).sum() + 0.5 * (neg == pos).sum()) / max(neg.size, 1)
        f, v = full.ravel(), full[px_all[i, 1], px_all[i, 0]]
        out[j, 2] = _nss(f, v, _FR["snap"])
        if logp is not None:  # Haoze's 'density' mode: upsample the log density, renormalise, exp
            lf = upsample(logp[i], centred=centred)
            d = np.exp(lf - logsumexp(lf))
            out[j, 3] = _nss(d.ravel(), d[px_all[i, 1], px_all[i, 0]], _FR["snap"])
            dr = snap(d)
            pd_ = dr[px_all[i, 1], px_all[i, 0]]
            out[j, 4] = ((dr < pd_).sum() + 0.5 * (dr == pd_).sum()) / dr.size
    return out


def full_resolution_metrics(maps: np.ndarray, xy: np.ndarray, pic: np.ndarray, *, logp: np.ndarray | None = None,
                            centred: bool = True, snap: bool = True, procs: int = 1) -> np.ndarray:
    """Per fixation [N, 5]: AUC (all pixels as negatives, ties 1/2), sAUC (the fixations on other pictures as
    negatives), NSS of the map, NSS and AUC of the calibrated density ``logp`` (NaN without it); each map upsampled to
    1680 x 1050 (pysaliency / Haoze's ``scores_full_resolution``). ``snap``: _snap before ranking (False = his)."""
    _FR.update(maps=maps, xy=np.asarray(xy, float), pic=np.asarray(pic), centred=centred, logp=logp, snap=snap)
    chunks = np.array_split(np.arange(len(maps)), max(1, procs * 4))
    if procs > 1:
        with Pool(procs) as pool:
            parts = pool.map(_fr_job, chunks, chunksize=1)
    else:
        parts = [_fr_job(c) for c in chunks]
    return np.concatenate(parts)


def at_cells(logp: np.ndarray, rc: np.ndarray) -> np.ndarray:
    return logp[np.arange(len(logp)), rc[:, 0], rc[:, 1]]


# ---------------------------------------------------------------------------------------------------------- test A


def predicted_lengths(maps: np.ndarray, kind: str, prev_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PROTOCOL Test A 6, per map (native resolution) and the person's current fixation ``prev_xy`` (normalised):
    the length (deg) of the saccade to the map's top cell (centre of the cells equal to the maximum), and the expected
    length under the map's own density (uncalibrated; NaN for 'score' maps, which have none)."""
    n, h, w = maps.shape
    cx = (np.arange(w) + 0.5) / w * IMAGE_SIZE[0]
    cy = (np.arange(h) + 0.5) / h * IMAGE_SIZE[1]
    prev = np.asarray(prev_xy, float) * IMAGE_SIZE
    top = np.empty(n)
    for i, m in enumerate(maps):
        rc = np.argwhere(m == m.max()).mean(0)
        p = np.array([(rc[1] + 0.5) / w * IMAGE_SIZE[0], (rc[0] + 0.5) / h * IMAGE_SIZE[1]])
        top[i] = np.hypot(*(p - prev[i])) / PPD
    lp = uncalibrated_log_probs(maps, kind)
    if lp is None:
        return top, np.full(n, np.nan)
    d = np.hypot(cx[None, None, :] - prev[:, 0, None, None], cy[None, :, None] - prev[:, 1, None, None]) / PPD
    return top, (np.exp(lp) * d).sum((1, 2))


def zip_logpix(src) -> np.ndarray | None:
    """c1's exports of our policies: ``logpix.npy`` in the zip (log of display pixels per cell). Their density is
    softmax(score + logpix). None for other sources."""
    s = str(src)
    if ".zip:" not in s:
        return None
    with zipfile.ZipFile(s.split(".zip:")[0] + ".zip") as zf:
        if "logpix.npy" not in zf.namelist():
            return None
        return np.load(io.BytesIO(zf.read("logpix.npy")))


def grid_values(maps: np.ndarray, kind: str, shape, centred: bool = True) -> np.ndarray:
    """The values every calibration form starts from, on grid ``shape``: the method's density ('logit': softmax,
    'prob': normalised), resized keeping its mass and renormalised; 'score' maps: the scores resized."""
    if kind == "score":
        return resize(maps, shape, centred)
    p = resize(np.exp(uncalibrated_log_probs(maps, kind)), shape, centred)
    return p / p.sum((1, 2), keepdims=True)


BAN_FLOOR = 1e-12  # density of a banned cell before renormalising (Haoze's IOR_FLOOR; HAT, IVSN, SemBA records)


def ban_at_scoring(maps: np.ndarray, kind: str, df: pd.DataFrame, people: dict, low: float) -> tuple[np.ndarray, str]:
    """The revisit ban for maps that have none (our models, the cosine map), at scoring (PROTOCOL Test A 1): for the
    row of fixation k of a person (``person_idx``: position in the fixation file, which flatten_conditional checks
    against the record), the cells of that person's f_0..f_{k-1} (one cell per fixation, the map's own
    grid) are banned. Density maps ('logit', 'prob') become densities with BAN_FLOOR there, renormalised (as the
    other methods' ban records); 'score' maps get ``low`` there (the lowest value of the method's maps without the
    ban). Returns (maps, kind)."""
    n, h, w = maps.shape
    hist = {}
    for (target, pic), t in people.items():
        for s, xy in enumerate(t["xy"]):
            hist[(target, pic, s)] = _pixels(xy, (w, h))
    if kind == "score":
        out = np.array(maps, np.float64)
    else:
        out = np.exp(uncalibrated_log_probs(maps, kind))
    for i, (target, pic, s, k) in enumerate(df[["target", "picture", "person_idx", "k"]].itertuples(index=False)):
        c = hist[(target, pic, int(s))][:k]
        out[i, c[:, 1], c[:, 0]] = low if kind == "score" else 0.0
    if kind == "score":
        return out, "score"
    out = np.where(out > 0, out, BAN_FLOOR)
    return out / out.sum((1, 2), keepdims=True), "prob"


def _form_tag(form: str) -> str:
    return form.replace("-", "")


def test_a(models: list[dict], people: dict, condition: str, *, centred: bool = True, fit_fn: Callable = fit_ours_info,
           forms=FORMS, folds: dict[str, int] | None = None, grids=(GRID, GRID_CHECK), snap: bool = True,
           procs: int = 8, fit_procs: int | None = None, fit_n: int | None = None, fit_seed: int = 0,
           store: str | None = None) -> pd.DataFrame:
    """Test A table for ``models``: dicts with name, variant ('noban' / 'ban'), kind (KINDS), src (folder, tar,
    ``x.tar:PREFIX`` or ``x.zip:PREFIX``), checkpoint (text), ban_at_scoring (variant 'ban' made here from the maps
    without a ban: ban_at_scoring), logpix (added to 'logit' maps; default: the zip's logpix.npy).
    Per form f in ``forms`` (FORMS; suffix _std / _rankfix): LL_cal_f, IG_cal_f (40x64; also on 20x32 with the
    suffix _20x32), NSS_cal_f and AUC_density_f (the calibrated density at full resolution). 'std' = the values as
    they are (grid_values; Kümmerer's standard conversion, banned cells untouched); 'rank-fix' = rank_fix, banned
    cells first set to the lowest value of the method's maps without the ban (canvit_manager 2026-12-16).
    A 'ban' variant needs the same model's 'noban' variant in the list.
    ``folds``: picture -> fold (default: picture_folds of the condition's pictures). ``forms=()``: no fits (AUC,
    sAUC, uncalibrated only). ``fit_procs``: processes for the fits (1 for a GPU fit_fn). ``fit_n``: each fold's
    calibration is fitted on fit_subsets(n, seed) of the other folds' fixations (None: all). ``store``: see
    calibrate_many (a restart skips finished fits).
    NSS_raw (NSS of the raw map) is kept only to reproduce other people's tables: it changes with how peaked a map is,
    so it is NOT for reporting; report NSS_cal_f."""
    folds = folds or picture_folds([p for _, p in people])
    cb = {g: centre_bias_loo(people, g) for g in grids}
    lows: dict = {}  # (name, grid) -> lowest value without the ban; (name, None) -> on the native maps
    loaded, inputs = [], {}
    for mi, m in enumerate(sorted(models, key=lambda m: m["variant"] != "noban")):  # each 'noban' first
        df, maps = flatten_conditional(m["src"], people)
        kind = m["kind"]
        if kind == "logit":
            lpx = m["logpix"] if "logpix" in m else zip_logpix(m["src"])
            if lpx is not None:
                maps = maps + np.asarray(lpx, np.float32)
        if m["variant"] == "noban":
            lows[(m["name"], None)] = float(maps.min())
        elif (m["name"], None) not in lows:
            raise ValueError(f"{m['name']}: the 'ban' variant needs the 'noban' variant")
        if m.get("ban_at_scoring"):
            maps, kind = ban_at_scoring(maps, kind, df, people, lows[(m["name"], None)])
        df.insert(0, "model", m["name"])
        df.insert(1, "variant", m["variant"])
        df.insert(2, "checkpoint", m.get("checkpoint", ""))
        df.insert(3, "condition", condition)
        df["fold"] = df.picture.map(folds).astype(int)
        subsets = fit_subsets(df, fit_n, fit_seed) if fit_n and forms else None
        xy = df[["x", "y"]].to_numpy()
        trial = (df.target + "/" + df.picture).to_numpy()
        fr = full_resolution_metrics(maps, xy, df.picture.to_numpy(), centred=centred, snap=snap, procs=procs)
        df["AUC"], df["sAUC"], df["NSS_raw"] = fr[:, 0], fr[:, 1], fr[:, 2]
        prev = df[["x_prev", "y_prev"]].to_numpy()
        df["pred_len_top"], df["pred_len_exp"] = predicted_lengths(maps, kind, prev)
        df["person_len"] = np.hypot(*((xy - prev) * IMAGE_SIZE).T) / PPD
        for g in grids:
            v = grid_values(maps, kind, g, centred)
            rc = _pixels(xy, (g[1], g[0]))[:, ::-1]
            if m["variant"] == "noban":
                lows[(m["name"], g)] = float(v.min())
                if g == grids[0] and kind != "score":  # uncalibrated: the method's own density
                    lu = np.log(v)
                    lcb = np.log(np.stack([cb[g][p] for p in df.picture]))
                    df["LL_uncal"] = (at_cells(lu, rc) + np.log(g[0] * g[1])) / np.log(2)
                    df["IG_uncal"] = (at_cells(lu, rc) - at_cells(lcb, rc)) / np.log(2)
            for f in forms:
                x = v if f == "std" else np.maximum(v, lows[(m["name"], g)])
                inputs[(mi, g, f)] = dict(x=x.astype(np.float32), rc=rc, group=trial, fold=df.fold.to_numpy(),
                                          form=f, fit_fn=fit_fn, fit_masks=subsets)
        if "LL_uncal" not in df:
            df["LL_uncal"] = df["IG_uncal"] = np.nan
        loaded.append((mi, df, maps, xy, trial))
    infos: dict = {}
    logps = (calibrate_many(inputs, procs=procs if fit_procs is None else fit_procs, store=store, infos=infos)
             if inputs else {})
    frames = []
    for mi, df, maps, xy, trial in loaded:
        for gi, g in enumerate(grids):
            rc = _pixels(xy, (g[1], g[0]))[:, ::-1]
            lcb = np.log(np.stack([cb[g][p] for p in df.picture]))
            for f in forms:
                logp, tag = logps.pop((mi, g, f)), _form_tag(f)
                suf = f"_{tag}" if gi == 0 else f"_{tag}_{g[0]}x{g[1]}"
                df["LL_cal" + suf] = (at_cells(logp, rc) + np.log(g[0] * g[1])) / np.log(2)
                df["IG_cal" + suf] = (at_cells(logp, rc) - at_cells(lcb, rc)) / np.log(2)
                fi = {fo: infos.get(((mi, g, f), fo)) or {} for fo in np.unique(df.fold)}  # SLSQP: 9 = hit maxiter
                df["fit_nit" + suf] = df.fold.map(lambda fo: fi[fo].get("nit", -1)).astype(int)
                df["fit_status" + suf] = df.fold.map(lambda fo: fi[fo].get("status", -1)).astype(int)
                df["fit_loss" + suf] = df.fold.map(lambda fo: fi[fo].get("fun", np.nan)).astype(float)
                if gi == 0:
                    frc = full_resolution_metrics(maps, xy, df.picture.to_numpy(), logp=logp, centred=centred,
                                                  snap=snap, procs=procs)
                    df["NSS_cal" + suf], df["AUC_density" + suf] = frc[:, 3], frc[:, 4]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def reference_rows(people: dict, condition: str, *, centred: bool = True, folds: dict[str, int] | None = None,
                   grid=GRID, snap: bool = True, procs: int = 8) -> pd.DataFrame:
    """The two reference rows of test A in the same columns (PROTOCOL Test A 6), both static densities, no calibration:
    'centre bias': the picture's leave-one-picture-out density (Haoze's ``score_center_bias_loo``; IG 0 by design);
    'people': per person, a KDE of the OTHER people's fixations on the trial mixed with the centre bias,
    (1 - w) KDE + w CB, (sigma, w) chosen per fold on the other folds' image-averaged LL (Haoze's
    ``score_human_loo``)."""
    folds = folds or picture_folds([p for _, p in people])
    cb = centre_bias_loo(people, grid)
    rows, maps_h, maps_c = [], [], []
    for (target, pic), t in sorted(people.items()):
        hists = [_grid_hist(xy[1:], grid) if len(xy) > 1 else np.zeros(grid) for xy in t["xy"]]
        total = sum(hists)
        n_left = np.bincount(np.concatenate([np.arange(1, len(xy)) for xy in t["xy"]]), minlength=16)
        for s, xy in enumerate(t["xy"]):
            for k in range(1, len(xy)):
                rows.append((pic, target, t["subject"][s], k, int(n_left[k]), float(xy[k, 0]), float(xy[k, 1]),
                             *map(float, t["bbox"])))
                maps_h.append(total - hists[s])
                maps_c.append(cb[pic])
    base = pd.DataFrame(rows, columns=["picture", "target", "person", "k", "n_people_k", "x", "y",
                                       "bx", "by", "bw", "bh"])
    base["condition"], base["checkpoint"] = condition, ""
    base["fold"] = base.picture.map(folds).astype(int)
    xy = base[["x", "y"]].to_numpy()
    rc = _pixels(xy, (grid[1], grid[0]))[:, ::-1]
    trial = (base.target + "/" + base.picture).to_numpy()
    cbm = np.stack(maps_c)
    hist = np.stack(maps_h)
    lcb = at_cells(np.log(cbm), rc)
    # people: the KDE's density at the fixation for every bandwidth, then the mixture's log-likelihood for every w
    kde = []
    for b in HUMAN_BANDWIDTHS:
        k = gaussian_filter(hist, (0, b, b), mode="nearest")
        s = k.sum((1, 2), keepdims=True)
        k = np.where(s > 0, k / np.where(s > 0, s, 1), cbm)
        kde.append(at_cells(k, rc))
    kde = np.stack(kde)
    w = np.asarray(HUMAN_MIX)[:, None, None]
    lp_all = np.log((1 - w) * kde[None] + w * np.exp(lcb)[None, None])  # [W, B, N]
    dens = np.empty_like(hist)
    for f in np.unique(base.fold):
        test = base.fold.to_numpy() == f
        score = np.array([[_image_average(lp[~test], trial[~test]) for lp in row] for row in lp_all])
        wi, bi = np.unravel_index(np.argmax(score), score.shape)
        k = gaussian_filter(hist[test], (0, HUMAN_BANDWIDTHS[bi], HUMAN_BANDWIDTHS[bi]), mode="nearest")
        s = k.sum((1, 2), keepdims=True)
        k = np.where(s > 0, k / np.where(s > 0, s, 1), cbm[test])
        dens[test] = (1 - HUMAN_MIX[wi]) * k + HUMAN_MIX[wi] * cbm[test]
    out = []
    for name, d in (("people", dens), ("centre bias", cbm)):
        df = base.copy()
        df.insert(0, "model", name)
        df.insert(1, "variant", "noban")
        lp = at_cells(np.log(d), rc)
        df["LL_cal"] = (lp + np.log(grid[0] * grid[1])) / np.log(2)  # a density already: no calibration
        df["IG_cal"] = (lp - lcb) / np.log(2)
        fr = full_resolution_metrics(d, xy, base.picture.to_numpy(), logp=np.log(d), centred=centred, snap=snap,
                                     procs=procs)
        df["AUC"], df["sAUC"], df["NSS_raw"], df["NSS_cal"], df["AUC_density"] = fr.T
        out.append(df)
    return pd.concat(out, ignore_index=True)


def _image_average(v: np.ndarray, group: np.ndarray) -> float:
    _, g = np.unique(group, return_inverse=True)
    return float((np.bincount(g, v) / np.bincount(g)).mean())


# ---------------------------------------------------------------------------------------------------------- test B


def _in_box(xy_px: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The point lies strictly inside the box (COCO-Search18's rule)."""
    return (xy_px[:, 0] > b[0]) & (xy_px[:, 0] < b[0] + b[2]) & (xy_px[:, 1] > b[1]) & (xy_px[:, 1] < b[1] + b[3])


def _cell_hits(xy_px: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The 52.5-px cell (20 x 32 over the display) of the point overlaps the box (our found_cell rule)."""
    cw, ch = IMAGE_SIZE[0] / CELL_GRID[1], IMAGE_SIZE[1] / CELL_GRID[0]
    c0 = np.floor(np.clip(xy_px[:, 0], 0, IMAGE_SIZE[0] - 1e-6) / cw) * cw
    r0 = np.floor(np.clip(xy_px[:, 1], 0, IMAGE_SIZE[1] - 1e-6) / ch) * ch
    return (c0 < b[0] + b[2]) & (c0 + cw > b[0]) & (r0 < b[1] + b[3]) & (r0 + ch > b[1])


def scanpath_rows(xy: np.ndarray, bbox: np.ndarray, n_sacc: int = 6) -> list[tuple]:
    """Per saccade t = 1..n_sacc of one scanpath (normalised [L, 2], f_0 the start; missing steps NaN): exists, x, y,
    hit_point / hit_cell (fixation t on the target), before_point / before_cell (one of f_0..f_{t-1} was),
    sacc_len_deg, dist_before_deg (from f_{t-1} to the box centre), cos_to_target (saccade vs direction to the box
    centre), gain_deg (distance to the box centre lost by the saccade)."""
    px = np.asarray(xy, float) * IMAGE_SIZE
    L = len(px)
    pt, ce = _in_box(px, bbox), _cell_hits(px, bbox)
    centre = np.array([bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2])
    out = []
    for t in range(1, n_sacc + 1):
        if t >= L:
            out.append((t, False) + (np.nan,) * 2 + (False,) * 4 + (np.nan,) * 4)
            continue
        a, b = px[t - 1], px[t]
        v, to = b - a, centre - a
        d0, d1 = np.hypot(*to), np.hypot(*(centre - b))
        nv = np.hypot(*v)
        out.append((t, True, *(b / IMAGE_SIZE), bool(pt[t]), bool(ce[t]), bool(pt[:t].any()), bool(ce[:t].any()),
                    nv / PPD, d0 / PPD, float(v @ to / (nv * d0)) if nv and d0 else np.nan, (d0 - d1) / PPD))
    return out


B_COLUMNS = ["t", "exists", "x", "y", "hit_point", "hit_cell", "before_point", "before_cell", "sacc_len_deg",
             "dist_before_deg", "cos_to_target", "gain_deg"]


def test_b(models: list[dict], people: dict, condition: str, n_sacc: int = 6) -> pd.DataFrame:
    """Test B table: one row per scanpath x saccade t for every model (dicts with name, variant, src: free-running
    trial records, key: the record field with the scanpath, default 'scanpath_xy', e.g. 'nonstop_xy' for HAT
    forced to 6 saccades; target_key: the record field with the method's target map per step [T, h, w] (or
    [K, T, h, w]), for map_peak_point / map_peak_cell at step t = whether the map known before saccade t has its peak
    in the box (PROTOCOL Test B 4b; a peak outside the display counts as not in the box), NaN without one (sampled
    scanpaths); target_lag: index of that map = t - target_lag (c1's target_map[g] is the map after fixation g: lag 1); checkpoint) and for the people of the fixation file (model 'people', one scanpath per
    person, with 'correct'). Rollouts of a record are rows with rollout 0, 1, ... Instead of src, ``records``: the
    records themselves (e.g. sampled_records of our sampled.npz). ``people=None``: no people rows.
    Target-directedness (PROTOCOL Test B 4) is computed from it: directedness()."""
    rows = []
    for m in models:
        for rec in (m["records"] if "records" in m else iter_records(m["src"])):
            target, pic = trial_key(rec)
            sp = np.asarray(rec[m.get("key", "scanpath_xy")], float)
            sp = sp[None] if sp.ndim == 2 else sp
            bbox = np.asarray(rec["bbox"], float)
            tm = rec.get(m["target_key"]) if m.get("target_key") else None
            if m.get("target_key") and tm is None:
                raise KeyError(f"{m['name']}: the records have no field {m['target_key']!r}")
            if tm is not None and tm.ndim == 3:
                tm = tm[None]
            # c1's exports: the head's peak on the full 32x32 grid (display rows 6-25); a peak in the border is not in
            # the box (canvit_manager 2026-12-16), though target_map (display rows only) has its peak elsewhere
            pc = rec.get("target_peak_cell") if tm is not None else None
            for r, xy in enumerate(sp):
                xy = xy[(xy[:, 0] >= 0)]
                for row in scanpath_rows(xy, bbox, n_sacc):
                    peak = (np.nan, np.nan)
                    i = row[0] - m.get("target_lag", 0)
                    if tm is not None and 0 <= i < tm.shape[1]:
                        pt, ce = map_peak_hits(tm[min(r, len(tm) - 1), i], bbox)
                        if pc is not None and not 6 <= int(np.asarray(pc).reshape(-1)[i]) // 32 <= 25:
                            pt = ce = False
                        peak = (pt, ce)
                    rows.append((m["name"], m["variant"], m.get("checkpoint", ""), pic, target, -1, r, 1, *row, *peak))
    for (target, pic), t in (people or {}).items():
        for s, xy in enumerate(t["xy"]):
            for row in scanpath_rows(xy, t["bbox"], n_sacc):
                rows.append(("people", "", "", pic, target, t["subject"][s], 0, t["correct"][s], *row, np.nan, np.nan))
    df = pd.DataFrame(rows, columns=["model", "variant", "checkpoint", "picture", "target", "person", "rollout",
                                     "correct", *B_COLUMNS, "map_peak_point", "map_peak_cell"])
    df.insert(3, "condition", condition)
    return df


def sampled_records(path: str, condition: str):
    """Trial records of one condition from c1's ``<model>_<cue>_sampled.npz`` (scanpath_xy [n, R, L, 2], bbox, task,
    name, condition), for test_b(records=...)."""
    z = np.load(path, allow_pickle=False)
    for i in np.flatnonzero(z["condition"] == condition):
        yield {"scanpath_xy": z["scanpath_xy"][i], "bbox": z["bbox"][i], "target_category": str(z["task"][i]),
               "image_path": str(z["name"][i])}


def directedness(df: pd.DataFrame, rule: str = "cell") -> pd.DataFrame:
    """Per model x variant x t: Spearman correlation over scanpaths between saccade length and the distance to the
    target before the saccade, on the saccades that count (exists, target not yet reached by ``rule``; the saccade
    that lands on it counts), with n (PROTOCOL Test B 4; our definition, as online.saccade_stats)."""
    keep = df.exists & ~df[f"before_{rule}"]
    out = []
    for (m, v, t), g in df[keep].groupby(["model", "variant", "t"]):
        rho = g.sacc_len_deg.rank().corr(g.dist_before_deg.rank()) if len(g) > 2 else np.nan
        out.append((m, v, t, len(g), rho, g.sacc_len_deg.median()))
    return pd.DataFrame(out, columns=["model", "variant", "t", "n", "rho_len_dist", "median_len_deg"])


def map_peak_hits(m: np.ndarray, bbox: np.ndarray) -> tuple[bool, bool]:
    """Whether a map's peak (centre of the cells equal to the maximum; negative maps work) lies in the box, by the
    point and the cell rule."""
    rc = np.argwhere(m == m.max()).mean(0) + 0.5
    p = np.array([rc[1] / m.shape[1], rc[0] / m.shape[0]]) * IMAGE_SIZE
    return bool(_in_box(p[None], bbox)[0]), bool(_cell_hits(p[None], bbox)[0])


def localisation(src, index: int = 1, subject: int = 0) -> pd.DataFrame:
    """Per trial: the peak of a target map (default: map 1 of the first person of a conditional record, the map
    before the first saccade) and whether it lies in the box. Peak = mean of the cells equal to the maximum (works for
    negative maps, c2's peak_vs_box fix)."""
    rows = []
    for rec in iter_records(src):
        target, pic = trial_key(rec)
        hm = rec["heatmaps"]
        m = hm[subject, index] if hm.ndim == 4 else hm[index]
        rc = np.argwhere(m == m.max()).mean(0) + 0.5
        p = np.array([rc[1] / m.shape[1], rc[0] / m.shape[0]]) * IMAGE_SIZE
        b = np.asarray(rec["bbox"], float)
        rows.append((pic, target, p[0], p[1], bool(_in_box(p[None], b)[0]), bool(_cell_hits(p[None], b)[0])))
    return pd.DataFrame(rows, columns=["picture", "target", "peak_x", "peak_y", "peak_in_box", "peak_cell_hit"])


# ---------------------------------------------------------------------------------------------------------- statistics


def trial_means(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per model x variant x trial: the mean over its rows (Haoze's per-trial means)."""
    return df.groupby(["model", "variant", "condition", "picture", "target"], as_index=False)[metric].mean()


def summary(df: pd.DataFrame, metrics=("AUC", "sAUC", "IG_cal_std", "NSS_cal_std", "IG_uncal", "IG_cal_std_20x32")
            ) -> pd.DataFrame:
    """Per model x variant x condition: the mean over trials of the per-trial means (Haoze's summary)."""
    out = []
    for m in metrics:
        if m in df:
            t = trial_means(df, m)
            out.append(t.groupby(["model", "variant", "condition"])[m].mean())
    return pd.concat(out, axis=1).reset_index()


def bootstrap(df: pd.DataFrame, metric: str, ref: tuple[str, str] | None = None, n: int = 2000,
              seed: int = 0) -> pd.DataFrame:
    """Mean over trials and its 95 % interval from resampling PICTURES (all trials of a drawn picture go together);
    with ``ref`` = (model, variant), also the paired difference to it on the pictures both have."""
    t = trial_means(df, metric)
    rng = np.random.default_rng(seed)
    pics = np.array(sorted(t.picture.unique()))
    draws = rng.integers(len(pics), size=(n, len(pics)))
    out = []

    def per_pic(g):
        return g.groupby("picture")[metric].agg(["sum", "count"]).reindex(pics)

    ref_pp = per_pic(t[(t.model == ref[0]) & (t.variant == ref[1])]) if ref else None
    for (m, v, c), g in t.groupby(["model", "variant", "condition"]):
        pp = per_pic(g)
        s, k = pp["sum"].fillna(0).to_numpy(), pp["count"].fillna(0).to_numpy()
        boot = s[draws].sum(1) / np.maximum(k[draws].sum(1), 1)
        row = {"model": m, "variant": v, "condition": c, "metric": metric, "mean": s.sum() / k.sum(),
               "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5), "n_trials": int(k.sum())}
        if ref_pp is not None:
            both = (k > 0) & (ref_pp["count"].fillna(0).to_numpy() > 0)
            d = np.where(both, s / np.maximum(k, 1) - ref_pp["sum"].fillna(0).to_numpy()
                         / np.maximum(ref_pp["count"].fillna(0).to_numpy(), 1), 0.0)
            bd = (d[draws] * both[draws]).sum(1) / np.maximum(both[draws].sum(1), 1)
            row.update(diff=d[both].mean(), diff_lo=np.percentile(bd, 2.5), diff_hi=np.percentile(bd, 97.5),
                       n_paired_pictures=int(both.sum()))
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------------------- CLI


def _write(df: pd.DataFrame, out: str) -> None:
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    df.to_parquet(out, index=False) if out.endswith(".parquet") else df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} rows")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test", choices=["a", "b", "reference"])
    ap.add_argument("--fixations", required=True, help="COCO-Search18 fixation JSON of the condition (people)")
    ap.add_argument("--condition", required=True, choices=["TP", "TA"])
    ap.add_argument("--model", action="append", default=[],
                    help="a: NAME:VARIANT:KIND[:here]=SRC (variant noban|ban, kind logit|prob|score, 'here': the "
                         "ban is made at scoring from SRC's maps without one); b: NAME:VARIANT[:KEY[:TARGET_KEY]]=SRC (KEY the "
                         "scanpath field, default scanpath_xy; TARGET_KEY the per-step target-map field)")
    ap.add_argument("--checkpoint", action="append", default=[], help="NAME=text: what the model is, per row")
    ap.add_argument("--resize", choices=["centred", "haoze"], default="centred")
    ap.add_argument("--procs", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", required=True, help=".parquet or .csv")
    a = ap.parse_args(argv)
    people = load_people(a.fixations)
    ckpt = dict(c.split("=", 1) for c in a.checkpoint)
    if a.test == "reference":
        _write(reference_rows(people, a.condition, centred=a.resize == "centred", procs=a.procs), a.out)
        return
    models = []
    for spec in a.model:
        head, src = spec.split("=", 1)
        f = head.split(":")
        m = {"name": f[0], "variant": f[1], "src": src, "checkpoint": ckpt.get(f[0], "")}
        if a.test == "a":
            m["kind"] = f[2]
            m["ban_at_scoring"] = len(f) > 3 and f[3] == "here"
        else:
            if len(f) > 2 and f[2]:
                m["key"] = f[2]
            if len(f) > 3:
                m["target_key"] = f[3]
        models.append(m)
    if a.test == "a":
        df = test_a(models, people, a.condition, centred=a.resize == "centred", procs=a.procs)
    else:
        df = test_b(models, people, a.condition)
    _write(df, a.out)


if __name__ == "__main__":
    main()

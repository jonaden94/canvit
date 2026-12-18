"""Human alignment measured DURING training (canvit_claude/canvit_working_guide.md §4): is the policy becoming more
human-like as it trains? A small fixed set of human scanpaths is scored teacher-forced against the LIVE task, model
and policy at the harness's eval steps (``--opts.human-eval-every N``), logged as ``val/human/*`` and never used to
select checkpoints: humans are measured, never optimised for.

Two halves:

- :func:`build` (offline, once; pysaliency): COCO-Search18 validation images, half target present and half target
  absent, with their COCO-Search18 scanpaths of that condition and their COCO-FreeView scanpaths (the FreeView
  validation images ARE COCO-Search18 validation images, pixel-identical, so the three sets share images). Per image:
  the letterboxed scene (uint8) and, on a fine 64 x 64 scene grid, the fraction of the image's pixels in each cell,
  the centre bias's mass (the full evaluation's leave-one-image-out KDE with the dataset's recorded fit) and a
  Gaussian KDE of the humans' fixations (1 deg). One ``.pt`` file; the training job needs nothing else.
- :class:`HumanEval` (training time; torch only): the policy's teacher-forced logits over the human scanpaths
  (``canvit_models.PolicyEpisode._episode``, the same code path as the standalone evaluation), scored on the policy's
  own grid G (the fine maps summed into G x G cells, 64 % G == 0):

  * ``ig_<set>``: IG over the centre bias, bits/fix, image-averaged (pysaliency's convention). Grid level: both
    densities are spread evenly over a cell's pixels, so the pixel terms cancel (earlier check: grid vs pixel
    level < 0.02 bits). At temperature 1, as trained; the standalone evaluation also reports the fitted tau.
  * ``ll_<set>``: log-likelihood over uniform, bits/fix, image-averaged.
  * ``entropy_<set>`` / ``entropy_human_<set>``: the policy map's entropy (nats over the image's cells, mean over
    scored fixations) and the entropy of the humans' KDE map on the same grid (mean over images).
  * ``sacc_len_<set>`` / ``sacc_len_human_<set>``: the mean saccade amplitude (deg) of the policy's OWN scanpaths
    (drawn at temperature 1 from the same density, ``sample_fixations`` long, one per human scanpath) and of the
    humans' first ``sample_fixations`` fixations.

  Sets: ``tp`` / ``ta`` with the scanpath's cue; ``fv`` without one (a search model: the equal-weight mixture over
  the 18 cues, as the standalone evaluation). The call leaves the training state untouched: RNG streams (global,
  CUDA, the policy's generator), train/eval modes.
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from canvit.core.preprocess import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

log = logging.getLogger(__name__)

FINE = 64  # the cached maps' scene grid; the policy grid G must divide it
SETS = ("tp", "ta", "fv")
VERSION = 2


# --- offline: the cache -----------------------------------------------------------------------------------------

def _fine_maps(stimulus: np.ndarray, log_density: np.ndarray, *, scene: int, frame
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fraction of the image's pixels, centre-bias mass) per fine scene cell [FINE*FINE] of one stimulus, and the
    fine cell of every pixel [h, w] (models._pixel_cells: the cell of the pixel's centre)."""
    from .models import _pixel_cells
    h, w = stimulus.shape[:2]
    cell, count = _pixel_cells(h, w, scene, FINE, frame)
    ld = np.asarray(log_density, np.float64)
    cb = np.bincount(np.asarray(cell).ravel(), weights=np.exp(ld - ld.max()).ravel(), minlength=FINE * FINE)
    return count / count.sum(), cb / cb.sum(), np.asarray(cell)


def _kde(points: np.ndarray, frac: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian KDE (sigma in scene units) of scene points [P, 2] as mass per fine cell, restricted to the image."""
    c = (np.arange(FINE) + 0.5) * (2.0 / FINE) - 1.0
    gx, gy = np.meshgrid(c, c)  # cell (row, col) = (y, x)
    d2 = (gx.ravel()[:, None] - points[:, 0]) ** 2 + (gy.ravel()[:, None] - points[:, 1]) ** 2
    m = np.exp(-0.5 * d2 / sigma ** 2).sum(1) * frac
    return m / m.sum()


def build(cs18, fv, *, fit_cs18: dict, fit_fv: dict, scene: int, frame, n_images: int = 12, seed: int = 0,
          ppd: float = 31.1, kde_deg: float = 1.0) -> dict:
    """The cache (see the module doc) from COCO-Search18 validation ``cs18`` and COCO-FreeView validation ``fv``,
    each ``(stimuli, fixations)`` as ``data.load_dataset`` returns them; ``fit_*`` the centre-bias fits
    (``evaluate.centre_bias_fit``) the full evaluation uses; ``n_images`` per condition, drawn with ``seed`` among
    the COCO-Search18 images that FreeView also shows. ``ppd``: pixels per degree of the displays (31.1 for both)."""
    from .data import ScanpathDataset, letterbox_geometry
    from .evaluate import centre_bias_model, select
    st_s, fx_s = cs18
    st_f, fx_f = fv
    stem = lambda p: Path(p).stem  # noqa: E731
    fv_index = {stem(p): i for i, p in enumerate(st_f.filenames)}
    rng = np.random.default_rng(seed)
    chosen: dict[str, np.ndarray] = {}
    taken: set[str] = set()  # a picture can be several COCO-Search18 stimuli (one per cue): draw each picture once
    for cond in ("tp", "ta"):
        n_of = np.unique(np.asarray(select(fx_s, condition=cond, limit=None).scanpaths.n))
        n_of = np.array([n for n in n_of if stem(st_s.filenames[n]) in fv_index and stem(st_s.filenames[n]) not in
                         taken])
        chosen[cond] = np.sort(rng.choice(n_of, min(n_images, len(n_of)), replace=False))
        taken |= {stem(st_s.filenames[n]) for n in chosen[cond]}
    images = np.concatenate([chosen["tp"], chosen["ta"]])  # cache image i = COCO-Search18 stimulus images[i]
    if len({stem(st_s.filenames[n]) for n in images}) != len(images):
        raise ValueError("a picture was drawn twice (two cues): its FreeView scanpaths would count twice")
    mean, std = (torch.tensor(v)[:, None, None] for v in (IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    out: dict[str, Any] = {"version": VERSION, "scene": scene, "frame": frame, "fine": FINE, "ppd": ppd,
                           "kde_deg": kde_deg, "seed": seed, "sets": {},
                           "stems": [stem(st_s.filenames[n]) for n in images],
                           "cs18_stimulus": [int(n) for n in images]}
    n_img = len(images)
    out["frac"] = torch.zeros(n_img, FINE * FINE)
    pix = torch.zeros(n_img, 3, scene, scene, dtype=torch.uint8)
    deg = torch.zeros(n_img)
    for cond, (st, fx, fit) in {"tp": (st_s, select(fx_s, condition="tp", limit=None), fit_cs18),
                                "ta": (st_s, select(fx_s, condition="ta", limit=None), fit_cs18),
                                "fv": (st_f, fx_f, fit_fv)}.items():
        cb_model = centre_bias_model(st, fx, fit)
        ds = ScanpathDataset(st, fx, scene_size=scene, frame=frame)
        sp_n = np.asarray(fx.scanpaths.n)
        rows: dict[str, list] = {"image": [], "cue": [], "fix": [], "length": [], "cell": []}
        cb, human = torch.zeros(n_img, FINE * FINE), torch.zeros(n_img, FINE * FINE)
        for i, n_s in enumerate(images):
            if cond != "fv" and n_s not in chosen[cond]:
                continue
            n = int(n_s) if cond != "fv" else fv_index[stem(st_s.filenames[n_s])]
            stim = st.stimuli[n]
            frac, cbm, pcell = _fine_maps(stim, cb_model.log_density(stim), scene=scene, frame=frame)
            out["frac"][i], cb[i] = torch.from_numpy(frac).float(), torch.from_numpy(cbm).float()
            h, w = stim.shape[:2]
            ch, cw, _, _ = letterbox_geometry(h, w, scene, frame)
            deg[i] = (w / cw) * (scene / 2) / ppd  # degrees per scene unit
            points = []
            for k in np.flatnonzero(sp_n == n):
                item = ds[int(k)]
                if not pix[i].any():  # the first scanpath of the image (the sets show the same pixels)
                    pix[i] = (item["image"] * std + mean).mul(255).round().clamp(0, 255).to(torch.uint8)
                rows["image"].append(i)
                rows["cue"].append(int(item["cue"]))
                rows["fix"].append(item["fix"])
                rows["length"].append(int(item["n_fix"]))
                L_k = int(item["n_fix"])  # each fixation's fine cell from its PIXEL, as pysaliency / models score it
                xs = np.clip(np.asarray(fx.scanpaths.xs[k][:L_k], float).astype(int), 0, w - 1)
                ys = np.clip(np.asarray(fx.scanpaths.ys[k][:L_k], float).astype(int), 0, h - 1)
                rows["cell"].append(torch.from_numpy(pcell[ys, xs]).long())
                points.append(item["fix"][1:].numpy())
            human[i] = torch.from_numpy(_kde(np.concatenate(points), frac, kde_deg / float(deg[i]))).float()
        L = max(rows["length"])
        fix = torch.full((len(rows["fix"]), L, 2), float("nan"))
        cells = torch.full((len(rows["fix"]), L), -1, dtype=torch.long)
        for j, (f, c) in enumerate(zip(rows["fix"], rows["cell"])):
            fix[j, :len(f)], cells[j, :len(c)] = f, c
        out["sets"][cond] = {"image": torch.tensor(rows["image"]), "cue": torch.tensor(rows["cue"]), "fix": fix,
                             "cell": cells,
                             "length": torch.tensor(rows["length"]), "cb": cb, "human": human,
                             "fit": dict(fit)}
        log.info("human subset %s: %d scanpaths on %d images", cond, len(rows["image"]),
                 len(set(rows["image"])))
    out["images"], out["deg_per_unit"] = pix, deg
    hw = [st_s.sizes[n] for n in images]
    out["hw"] = torch.tensor([[int(h), int(w)] for h, w in hw])
    out["content"] = torch.stack([_content(int(h), int(w), scene, frame) for h, w in hw])
    return out


def _tp_subset(st, fx_all, *, fit: dict, scene: int, frame, n_stimuli: int, per_stimulus: int,
               rng: np.random.Generator, ppd: float, kde_deg: float) -> dict:
    """``n_stimuli`` target-present stimuli with distinct pictures and ``per_stimulus`` of each one's scanpaths, from
    ``(st, fx_all)`` (one part of COCO-Search18, as ``data.load_dataset`` returns it): images, maps and scanpath rows
    in the cache's layout, plus the target box in scene coordinates (x0, y0, x1, y1). The centre bias is the
    leave-one-image-out KDE of ALL target-present fixations of that part, with the full evaluation's ``fit``."""
    from .data import ScanpathDataset, letterbox_geometry, pixel_to_scene
    from .evaluate import centre_bias_model, select
    fx = select(fx_all, condition="tp", limit=None)
    stem = lambda p: Path(p).stem  # noqa: E731
    sp_n = np.asarray(fx.scanpaths.n)
    cand = np.unique(sp_n)
    rng.shuffle(cand)
    chosen, taken = [], set()  # a picture can be several stimuli (one per cue): each picture at most once
    for n in cand:
        if stem(st.filenames[n]) not in taken:
            chosen.append(int(n))
            taken.add(stem(st.filenames[n]))
        if len(chosen) == n_stimuli:
            break
    images = np.sort(np.array(chosen))
    mean, std = (torch.tensor(v)[:, None, None] for v in (IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    n_img = len(images)
    out: dict[str, Any] = {"stems": [stem(st.filenames[n]) for n in images], "stimulus": [int(n) for n in images],
                           "frac": torch.zeros(n_img, FINE * FINE), "images": torch.zeros(n_img, 3, scene, scene,
                                                                                       dtype=torch.uint8),
                           "deg": torch.zeros(n_img), "cb": torch.zeros(n_img, FINE * FINE),
                           "human": torch.zeros(n_img, FINE * FINE)}
    cb_model = centre_bias_model(st, fx, fit)
    ds = ScanpathDataset(st, fx, scene_size=scene, frame=frame)
    bboxes = np.asarray(fx.scanpaths.scanpath_attributes["target_bbox"], float)  # stimulus px (x, y, w, h)
    rows: dict[str, list] = {"image": [], "cue": [], "fix": [], "length": [], "cell": [], "bbox": []}
    for i, n in enumerate(images):
        stim = st.stimuli[n]
        frac, cbm, pcell = _fine_maps(stim, cb_model.log_density(stim), scene=scene, frame=frame)
        out["frac"][i], out["cb"][i] = torch.from_numpy(frac).float(), torch.from_numpy(cbm).float()
        h, w = stim.shape[:2]
        ch, cw, _, _ = letterbox_geometry(h, w, scene, frame)
        out["deg"][i] = (w / cw) * (scene / 2) / ppd
        ks = np.flatnonzero(sp_n == n)
        ks = np.sort(rng.choice(ks, min(per_stimulus, len(ks)), replace=False))
        points = []
        for k in ks:
            item = ds[int(k)]
            if not out["images"][i].any():
                out["images"][i] = (item["image"] * std + mean).mul(255).round().clamp(0, 255).to(torch.uint8)
            L_k = int(item["n_fix"])
            xs = np.clip(np.asarray(fx.scanpaths.xs[k][:L_k], float).astype(int), 0, w - 1)
            ys = np.clip(np.asarray(fx.scanpaths.ys[k][:L_k], float).astype(int), 0, h - 1)
            x, y, bw, bh = bboxes[k]
            corners = torch.tensor([[x, y], [x + bw, y + bh]], dtype=torch.float64)
            rows["image"].append(i)
            rows["cue"].append(int(item["cue"]))
            rows["fix"].append(item["fix"])
            rows["length"].append(L_k)
            rows["cell"].append(torch.from_numpy(pcell[ys, xs]).long())
            rows["bbox"].append(pixel_to_scene(corners, hw=(h, w), scene=scene, frame=frame).reshape(4).float())
            points.append(item["fix"][1:].numpy())
        out["human"][i] = torch.from_numpy(_kde(np.concatenate(points), frac, kde_deg / float(out["deg"][i]))).float()
    L = max(rows["length"])
    fix = torch.full((len(rows["fix"]), L, 2), float("nan"))
    cells = torch.full((len(rows["fix"]), L), -1, dtype=torch.long)
    for j, (f, c) in enumerate(zip(rows["fix"], rows["cell"])):
        fix[j, :len(f)], cells[j, :len(c)] = f, c
    out["rows"] = {"image": torch.tensor(rows["image"]), "cue": torch.tensor(rows["cue"]), "fix": fix, "cell": cells,
                   "length": torch.tensor(rows["length"]), "bbox": torch.stack(rows["bbox"]), "fit": dict(fit)}
    hw = [st.sizes[n] for n in images]
    out["hw"] = torch.tensor([[int(h), int(w)] for h, w in hw])
    out["content"] = torch.stack([_content(int(h), int(w), scene, frame) for h, w in hw])
    return out


def build_fit_score(cs18_train, cs18_valid, *, fit: dict, scene: int, frame, n_stimuli: int = 100,
                    per_stimulus: int = 5, seed: int = 0, ppd: float = 31.1, kde_deg: float = 1.0) -> dict:
    """The cache for logging during training (c2, 2026-12-08; Jonathan's decisions via canvit_manager), two parts:

    - ``tp`` (SCORED): COCO-Search18 split1 VALID, target present, ``n_stimuli`` x ``per_stimulus`` scanpaths. Raw and
      calibrated IG, rho and W1 are measured here. (Jonathan, 12-08: the in-training eval scores on valid, overruling
      the no-valid rule for this; logging only, never selection.)
    - ``fit`` (CALIBRATION only): COCO-Search18 split1 TRAIN, target present, the same counts. pysaliency's calibration
      is fitted on these maps at every eval, frozen, and applied to the ``tp`` maps.

    The two parts share the cache's image list (valid images first). ``cs18_*``: ``(stimuli, fixations)`` as
    ``data.load_dataset`` returns them; ``fit`` the full evaluation's centre-bias fit (both parts)."""
    rng = np.random.default_rng(seed)
    parts = {name: _tp_subset(st, fx, fit=fit, scene=scene, frame=frame, n_stimuli=n_stimuli,
                              per_stimulus=per_stimulus, rng=rng, ppd=ppd, kde_deg=kde_deg)
             for name, (st, fx) in (("tp", cs18_valid), ("fit", cs18_train))}
    n_v = len(parts["tp"]["stems"])
    n_all = n_v + len(parts["fit"]["stems"])
    out: dict[str, Any] = {"version": VERSION, "kind": "fit_score", "scene": scene, "frame": frame, "fine": FINE,
                           "ppd": ppd, "kde_deg": kde_deg, "seed": seed, "sets": {},
                           "stems": parts["tp"]["stems"] + parts["fit"]["stems"],
                           "cs18_stimulus": parts["tp"]["stimulus"] + parts["fit"]["stimulus"],
                           "cs18_part": ["validation"] * n_v + ["train"] * (n_all - n_v)}
    for k in ("frac", "images", "deg", "hw", "content"):
        out[k] = torch.cat([parts["tp"][k], parts["fit"][k]])
    out["deg_per_unit"] = out.pop("deg")
    for name, off in (("tp", 0), ("fit", n_v)):
        P = parts[name]
        cb, human = torch.zeros(n_all, FINE * FINE), torch.zeros(n_all, FINE * FINE)
        cb[off:off + len(P["stems"])], human[off:off + len(P["stems"])] = P["cb"], P["human"]
        out["sets"][name] = P["rows"] | {"image": P["rows"]["image"] + off, "cb": cb, "human": human,
                                         "role": "score" if name == "tp" else "calibration"}
        log.info("human subset %s (%s): %d scanpaths on %d images", name,
                 "valid, scored" if name == "tp" else "train, calibration only", len(P["rows"]["image"]),
                 len(P["stems"]))
    return out


def _content(h: int, w: int, scene: int, frame) -> Tensor:
    from .data import pixel_to_scene
    return pixel_to_scene(torch.tensor([[0.0, 0.0], [float(w), float(h)]]), hw=(h, w), scene=scene,
                          frame=frame).reshape(4)


# --- training time: the evaluation -------------------------------------------------------------------------------

def _pool(maps: Tensor, g: int) -> Tensor:
    """[I, FINE*FINE] fine maps summed into [I, g*g] cells (row-major, cell = row * g + col)."""
    if FINE % g:
        raise ValueError(f"the policy grid {g} does not divide the cached grid {FINE}")
    k = FINE // g
    return maps.reshape(-1, g, k, g, k).sum((2, 4)).reshape(-1, g * g)


def _coarse(fine_cell: Tensor, g: int) -> Tensor:
    """Fine cell index (row * FINE + col) -> the policy grid's cell (row * g + col) that contains it."""
    k = FINE // g
    return (fine_cell // FINE // k) * g + (fine_cell % FINE) // k


def _image_average(v: Tensor, image: Tensor) -> float:
    """Mean over images of the per-image means (pysaliency ``average='image'``)."""
    ids, inv = torch.unique(image, return_inverse=True)
    z = torch.zeros(len(ids), dtype=torch.float64, device=v.device)
    s = z.clone().index_add_(0, inv, v.double())
    c = z.clone().index_add_(0, inv, torch.ones_like(v, dtype=torch.float64))
    return float((s / c).mean())


def _spearman(a: Tensor, b: Tensor) -> float:
    """Spearman's rank correlation (no tie correction; 0 for fewer than 3 points)."""
    if a.numel() < 3:
        return 0.0
    r = torch.stack([a.argsort().argsort().double(), b.argsort().argsort().double()])
    return float(torch.corrcoef(r)[0, 1].nan_to_num(0.0))


def saccade_stats(own: Tensor, human: Tensor, length: Tensor, bbox: Tensor, cell: float) -> dict[str, float]:
    """Saccade statistics of target-present trials, in scene units (ported from branch ``saccade-prior`` ce516a2,
    ``canvit/search/saccade_stats.py``; one-cell bins, Jonathan 2026-12-07). ``own`` [N, m, 2] the policy's own
    scanpaths (glimpse 0 = the start), ``human`` [N, L, 2] the humans' (NaN-padded, ``length`` [N] valid), ``bbox``
    [N, 4] the target box (x0, y0, x1, y1), ``cell`` the grid's cell width. Per saccade t = 1..m-1:

    - ``len_rho_t<t>``: Spearman's rho between the saccade's length and the distance from where it starts to the
      target box's centre (the policy's own scanpaths); ``len_rho_human_t<t>``: the same for the humans' saccade t
      (people on COCO-Search18 valid: .37 / .76 / .68).
    - ``sacc_w1_t<t>``: Wasserstein-1 distance (scene units) between the policy's and the humans' length histograms
      in ONE-CELL bins; ``sacc_w1``: their mean over t."""
    mid = torch.stack([(bbox[:, 0] + bbox[:, 2]) / 2, (bbox[:, 1] + bbox[:, 3]) / 2], -1)
    nb = int(math.ceil(2 * math.sqrt(2) / cell)) + 2
    out: dict[str, float] = {}
    w1s = []
    for t in range(1, own.shape[1]):
        lo = (own[:, t] - own[:, t - 1]).norm(dim=-1)
        out[f"len_rho_t{t}"] = _spearman(lo, (mid - own[:, t - 1]).norm(dim=-1))
        ok = length > t
        if ok.sum() < 3:
            continue
        lh = (human[ok, t] - human[ok, t - 1]).norm(dim=-1)
        out[f"len_rho_human_t{t}"] = _spearman(lh, (mid[ok] - human[ok, t - 1]).norm(dim=-1))
        hist = [torch.bincount((v / cell).round().long().clamp(max=nb - 1), minlength=nb).double() for v in (lo, lh)]
        q, h = (x / x.sum() for x in hist)
        w1s.append(float((q.cumsum(0) - h.cumsum(0)).abs().sum() * cell))
        out[f"sacc_w1_t{t}"] = w1s[-1]
    if w1s:
        out["sacc_w1"] = sum(w1s) / len(w1s)
    return out


def _content_box(frac: Tensor, g: int) -> tuple[slice, slice]:
    """The rows and columns of the g x g grid that hold image pixels in any of the images ``frac`` [I, g*g]. Every
    cell inside the box must hold pixels of every image (true for COCO-Search18's 1680x1050 displays, whose content
    is exactly 20 of 32 rows): the calibration runs pysaliency's module on the content cells only, so padding cells
    are masked by cropping them away, with no cell half-masked inside."""
    on = (frac > 0).reshape(-1, g, g)
    rows, cols = on.any(0).any(1).nonzero().flatten(), on.any(0).any(0).nonzero().flatten()
    r, c = slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)
    if not bool(on[:, r, c].all()):
        raise ValueError("the images' content does not fill one common rectangle of grid cells: the grid calibration "
                         "would have to mask cells inside pysaliency's module (not supported)")
    return r, c


def fit_calibration(sal: Tensor, cell_rc: Tensor, image: Tensor, *, blur_cells: float, maxiter: int = 1000,
                    init_seed: int | None = None, num_nonlinearity: int = 20):
    """pysaliency's Kümmerer et al. (PNAS 2015) saliency-map conversion, fitted on conditional maps: one
    (map, next fixation) pair per scored fixation instead of pysaliency's (static map, all fixations) per image.
    Everything else is pysaliency's, unchanged (Jonathan 2026-12-07): ``SaliencyMapProcessing`` with its defaults
    (target density, values logdensity, 20 nonlinearity and 12 centre-bias values), the SLSQP fit with its
    constraints (``_optimize_saliency_map_processing``), the input normalised to 0..1 by ONE global min / max (as
    ``optimize_saliency_map_conversion`` passes to ``NormalizedSaliencyMapModel``), and the image average
    (each image weighs one; ``average='image'``). ``sal`` [N, H, W] the maps (density per cell, content cells only),
    ``cell_rc`` [N, 2] the next fixation's (row, col), ``image`` [N] image ids, ``blur_cells`` pysaliency's
    initial blur (20 px) in cells. Returns ``(module, smin, smax)``; the module holds the fitted parameters and
    ``fit_info`` (SLSQP's nit, status (9 = stopped at maxiter), success, fun = final training loss, message).
    ``init_seed``: None = pysaliency's start; an int = a random start (convergence check, row 42, 2026-12-17): the
    nonlinearity's values plus N(0, 2) noise, sorted (stays monotone); centre-bias values U(0.5, 1.5); alpha
    U(0.3, 0.95); blur times exp(N(0, 0.5)). ``num_nonlinearity``: points of the monotone curve (pysaliency's 20;
    other values only for the curve-size test, row 42, 2026-12-18)."""
    from pysaliency.saliency_map_conversion_torch import SaliencyMapProcessing, _optimize_saliency_map_processing
    smin, smax = float(sal.min()), float(sal.max())
    x = ((sal - smin) / (smax - smin)).clamp(0, 1).float()
    mask = torch.zeros_like(x)
    mask[torch.arange(len(x)), cell_rc[:, 0], cell_rc[:, 1]] = 1.0
    _, inv, counts = torch.unique(image, return_inverse=True, return_counts=True)
    weight = (1.0 / counts[inv].double()).float()  # image average: the fixations of one image share weight one
    smp = SaliencyMapProcessing(nonlinearity_target="density", nonlinearity_values="logdensity",
                                num_nonlinearity=num_nonlinearity, num_centerbias=12, blur_radius=blur_cells).to(x.device)
    if init_seed is not None:
        rng = np.random.default_rng(init_seed)
        with torch.no_grad():
            ys, cb = smp.nonlinearity.ys, smp.centerbias.nonlinearity.ys
            ys.copy_(torch.from_numpy(np.sort(ys.detach().cpu().numpy() + rng.normal(0, 2.0, len(ys)))))
            cb.copy_(torch.from_numpy(rng.uniform(0.5, 1.5, len(cb))))
            smp.centerbias.alpha.fill_(float(rng.uniform(0.3, 0.95)))
            smp.blur.sigma.mul_(float(np.exp(rng.normal(0, 0.5))))
    batch = {"fixation_mask": mask, "weight": weight.to(x.device), "prediction_0000": x}
    with torch.enable_grad():
        res = _optimize_saliency_map_processing(smp, [batch], method="SLSQP", maxiter=maxiter,
                                                minimize_options={"iprint": 0, "disp": False})
    smp.fit_info = {"nit": int(res.nit), "status": int(res.status), "success": bool(res.success),
                    "fun": float(res.fun), "message": str(res.message)}
    smp.eval()
    return smp, smin, smax


@torch.no_grad()
def calibrated_log_probs(smp, smin: float, smax: float, sal: Tensor) -> Tensor:
    """[N, H, W] log probability per cell of the calibrated maps (pysaliency's module, frozen)."""
    x = ((sal - smin) / (smax - smin)).clamp(0, 1).float()
    return smp(x[:, None])[:, 0]


def _calib_job(j: dict) -> dict[str, float]:
    """One calibration (CPU, one thread): pysaliency's conversion (:func:`fit_calibration`) fitted on the ``fit`` maps
    (human TRAIN part), frozen, applied to the ``score`` maps (valid part). ``ig_cal_<s>``: the IG over the centre
    bias (bits/fix, image-averaged) of the calibrated score maps."""
    torch.set_num_threads(1)
    f, sc = j["fit"], j["score"]
    smp, smin, smax = fit_calibration(f["sal"], f["rc"], f["img"], blur_cells=f["blur"])
    lp = calibrated_log_probs(smp, smin, smax, sc["sal"])
    lp_cell = lp[torch.arange(len(lp)), sc["rc"][:, 0], sc["rc"][:, 1]]
    return {f"{sc.get('prefix', '')}ig_cal_{sc['s']}": _image_average((lp_cell - sc["cb_lp"]) / math.log(2),
                                                                       sc["img"])}


@dataclass
class HumanEval:
    """The cached human subset, ready to score a live policy. ``max_fixations``: glimpses per teacher-forced episode
    (fixations 1..max_fixations of each human scanpath are scored); ``sample_fixations``: length of the policy's own
    scanpaths (the anchor + n - 1 chosen; default the search policy's trained horizon of 4 glimpses).

    A prompt-cued search model (``--cfg.prompt.cue prompt``) is scored once per prompt type it validates
    (``SearchRunTask._eval_prompt_types``: text with a visual share < 1, visual with a share > 0), keys
    ``text/<key>`` and ``visual/<key>`` (as the search val). The cue is the scanpath's COCO-Search18 category: text =
    the plain category name (as the zero-shot COCO-Search18 val); visual = the category's average picture cue
    (``release.PrototypePrompts`` over its ``vp_test`` boxes, ``coco_prototype_boxes``; as ``data._with_test_prompts``).
    Each type has its own calibration (fitted on the train part's maps under that type's cue) and its own sampling
    stream (seeded per type, so a type's numbers do not depend on which other types run)."""

    data: dict
    device: torch.device
    max_fixations: int = 6
    sample_fixations: int = 4
    batch_size: int = 64
    seed: int = 0
    _maps: dict = field(default_factory=dict, repr=False)
    _pending: list = field(default_factory=list, repr=False)
    _fit_inputs: dict | None = field(default=None, repr=False)
    _prototypes: Any = field(default=None, repr=False)

    @classmethod
    def load(cls, path: Path, *, task: Any, device: torch.device, **kw) -> HumanEval:
        """The cache at ``path``, refused unless it was built for the task's scene size and display frame."""
        from .data import parse_display_frame
        data = torch.load(path, map_location="cpu", weights_only=False)
        if data.get("version") != VERSION:
            raise ValueError(f"{path}: cache version {data.get('version')}, this code reads {VERSION}; rebuild it")
        c = task.cfg
        scene = getattr(c, "scene_size", None) or getattr(c, "scene_resolution", None)
        frame = getattr(task, "display_frame", None)
        frame = parse_display_frame(frame) if isinstance(frame, str) else frame
        if scene is not None and scene != data["scene"]:
            raise ValueError(f"{path} was built for a {data['scene']} px scene; the {task.name} run's is {scene}")
        if frame != (tuple(data["frame"]) if data["frame"] is not None else None):
            raise ValueError(f"{path} was built for the display frame {data['frame']}; the {task.name} run trains "
                             f"on {frame}: rebuild it with that frame")
        return cls(data=data, device=device, **kw)

    def _grid_maps(self, g: int) -> dict:
        if g not in self._maps:
            d = self.data
            self._maps[g] = {"frac": _pool(d["frac"], g)} | {
                s: {"cb": _pool(d["sets"][s]["cb"], g), "human": _pool(d["sets"][s]["human"], g)} for s in d["sets"]}
        return self._maps[g]

    def _batch(self, s: str, rows: Tensor, ep: Any = None, prompt_type: str | None = None) -> dict:
        d, S = self.data, self.data["sets"][s]
        img = S["image"][rows]
        mean, std = (torch.tensor(v)[:, None, None] for v in (IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
        image = (d["images"][img].float() / 255 - mean) / std
        dev = self.device
        cue = S["cue"][rows].to(dev) if prompt_type is None else self._prompt(ep, S["cue"][rows], prompt_type)
        return {"image": image.to(dev), "cue": cue, "fix": S["fix"][rows].to(dev),
                "content": d["content"][img].to(dev), "hw": d["hw"][img], "img": img}

    def _prompt(self, ep: Any, cue: Tensor, prompt_type: str):
        """The encoded prompt (``search.prompt.Prompt``) of COCO-Search18 categories ``cue`` [B] for a prompt-cued
        search model: the plain category name (text) or the category's average picture cue (visual)."""
        from canvit.search.data import COCO_SEARCH18_CLASSES
        from canvit.search.task import resolve_cue
        names = [COCO_SEARCH18_CLASSES[int(c)] for c in cue]
        batch: dict[str, Any] = {"present": torch.ones(len(names), dtype=torch.bool), "text": names}
        if prompt_type == "visual":
            if self._prototypes is None:
                from canvit.search.release import PrototypePrompts, VisualPrompts, coco_prototype_boxes
                rd = ep.task.cfg.release_dir
                self._prototypes = PrototypePrompts(VisualPrompts(rd), coco_prototype_boxes(rd))
            idx = [self._prototypes.index(n) for n in names]
            if min(idx) < 0:
                missing = sorted({n for n, i in zip(names, idx) if i < 0})
                raise ValueError(f"no average picture cue for {missing}: the release's vp_test has no box of them")
            vp = [self._prototypes.sample(i) for i in idx]
            batch |= {k: torch.stack([v[k] for v in vp]) for k in ("vp_feat", "vp_cov")}
        return resolve_cue(ep.model, ep.task._cue_of(batch, self.device, ep.model, prompt_type))

    @torch.no_grad()
    def __call__(self, *, task: Any, model: Any, joint: Any) -> dict[str, float]:
        """The ``val/human/*`` numbers (keys without the prefix) of the live ``task``/``model``/``joint``."""
        from .canvit_models import PolicyEpisode
        from .data import clamp_to_content
        if joint is None:
            raise ValueError("human alignment needs the learned policy (joint is None)")
        restore = _snapshot(model, joint, self.device)
        try:
            model.eval()
            joint.scorer.eval()
            ep = PolicyEpisode(task=task, model=model, joint=joint, device=self.device,
                               amp=getattr(task.cfg, "amp", True))
            patcher = getattr(getattr(model, "canvit", model), "patcher", None)
            names = (list(patcher.retina_names) if getattr(patcher, "n_retinas", 1) > 1
                     and getattr(patcher, "fixed_retina", None) is None else None)
            self._pending = []
            t0 = time.perf_counter()
            if names is None:
                out = self._score_all(ep, clamp_to_content)
                t1 = time.perf_counter()
                self._run_calibrations()
                return out | self._timing(t0, t1)
            per: dict[str, dict[str, float]] = {}  # every retina, as the search val does (--cfg.retina all)
            try:
                for i, name in enumerate(names):
                    patcher.set_retinas(i)
                    per[name] = self._score_all(ep, clamp_to_content)
            finally:
                patcher.set_retinas(None)
            t1 = time.perf_counter()
            self._run_calibrations()
            timing = self._timing(t0, t1)
            keys = set.intersection(*(set(v) for v in per.values()))
            out = {k: sum(v[k] for v in per.values()) / len(per) for k in sorted(keys)}
            return out | {f"{name}/{k}": v for name, d in per.items() for k, v in d.items()} | timing
        finally:
            restore()

    def _timing(self, t0: float, t1: float) -> dict[str, float]:
        """Seconds in the episodes (GPU: teacher-forced maps + own scanpaths, every retina) and in the calibration
        fits (CPU) of this call; only for a cache with calibration (train subset)."""
        if not any("role" in S for S in self.data["sets"].values()):
            return {}
        return {"episodes_seconds": t1 - t0, "calibration_seconds": time.perf_counter() - t1}

    def _run_calibrations(self) -> None:
        """Fit every queued calibration (one per set and retina) and add its keys to the dict it came from. On CPU:
        pysaliency's SLSQP converges there in ~150 evaluations (~11 s for 950 maps of 20 x 32), while on a GPU float32
        makes it thrash (6,705 evaluations, 98 s, measured 2026-12-07). Several fits run in parallel spawned processes
        (CPU tensors only; the children never touch CUDA)."""
        jobs, self._pending = self._pending, []
        if not jobs:
            return
        n = min(len(jobs), len(os.sched_getaffinity(0)))
        if n <= 1:
            results = [_calib_job(j) for _, j in jobs]
        else:
            import multiprocessing as mp
            # spawn, not fork: after the training step's backward, autograd's threads make a forked child unsafe
            # (RuntimeError "Unable to handle autograd's threading in combination with fork-based multiprocessing")
            with mp.get_context("spawn").Pool(n) as pool:
                results = pool.map(_calib_job, [j for _, j in jobs], chunksize=1)
        for (out, _), r in zip(jobs, results):
            out.update(r)

    def _score_all(self, ep, clamp) -> dict[str, float]:
        types: list[str | None] = [None]
        if ep.is_search and getattr(ep.task, "_prompt_mode", False):
            types = list(ep.task._eval_prompt_types())
        out: dict[str, float] = {}
        for ty in types:
            prefix = "" if ty is None else f"{ty}/"
            gen = torch.Generator(device=self.device).manual_seed(self.seed)
            self._fit_inputs = None
            for s in sorted(self.data["sets"], key=lambda k: self.data["sets"][k].get("role") != "calibration"):
                res = self._score_set(ep, s, gen, clamp, ty)
                out |= {prefix + k: v for k, v in res.items()}
                self._pending = [(out if d is res else d, j) for d, j in self._pending]  # calibration lands in `out`
        return out

    def _score_set(self, ep, s: str, gen: torch.Generator, clamp, prompt_type: str | None = None
                   ) -> dict[str, float]:
        S, deg_of = self.data["sets"][s], self.data["deg_per_unit"]
        K = 0
        if ep.is_search and s == "fv":
            if prompt_type is not None:
                raise ValueError("free viewing (set 'fv') has no cue; a prompt-cued model is scored on 'tp' only")
            from canvit.search.data import COCO_SEARCH18_CLASSES
            K = len(COCO_SEARCH18_CLASSES)
        n = min(self.max_fixations, S["fix"].shape[1] - 1)
        ig, ll, H, img_of, amp, amp_h = [], [], [], [], [], []
        role = S.get("role")  # fit/score caches: "calibration" (maps only) or "score" (+ calibrated IG, rho, W1)
        extra = role == "score"
        lp_all, cell_all, cb_all, own_all = [], [], [], []
        maps = None
        # the cue mixture runs the scorer for all K cues: a quarter of the batch (the search head is skipped)
        for rows in torch.arange(len(S["image"])).split(max(1, self.batch_size // 4) if K else self.batch_size):
            b = self._batch(s, rows, ep, prompt_type)
            human = b["fix"].nan_to_num(0.0)
            logits = ep._episode(b, n, lambda t, sc: clamp(human[:, t], b["content"]), all_cues=K,
                                 heatmap=False)[0]["policy"]
            g = int(round(logits.shape[-1] ** 0.5))
            if maps is None:
                maps = self._grid_maps(g)
            frac = maps["frac"][b["img"]].to(self.device)
            logp = self._logp(logits, frac.log(), K)  # [B, n, G*G]
            cells = _coarse(S["cell"][rows][:, 1:n + 1].clamp_min(0), g).to(self.device)  # fixation t = 1..n
            lp = logp.gather(-1, cells[..., None])[..., 0]
            cb = maps[s]["cb"][b["img"]].to(self.device)
            valid = torch.arange(1, n + 1, device=self.device)[None] < S["length"][rows].to(self.device)[:, None]
            ig.append(((lp - cb.log().gather(-1, cells)) / math.log(2))[valid])
            if role is not None:
                lp_all.append(logp[valid])
                cell_all.append(cells[valid])
                cb_all.append(cb.log().gather(-1, cells)[valid])
            ll.append(((lp - frac.log().gather(-1, cells)) / math.log(2))[valid])
            img_of.append(b["img"].to(self.device)[:, None].expand_as(valid)[valid])
            if role == "calibration":  # the calibration part needs the teacher-forced maps only
                continue
            p = logp.exp()
            H.append(-(p * logp.nan_to_num(0.0, neginf=0.0)).sum(-1)[valid])
            # the policy's own scanpaths, from the same density at temperature 1
            m = self.sample_fixations

            def draw(t, sc):
                lq = self._logp(sc[:, None], frac.log(), K)[:, 0]
                idx = torch.multinomial(lq.exp(), 1, generator=gen).squeeze(1)
                c = (torch.arange(g, device=self.device, dtype=torch.float32) + 0.5) * (2.0 / g) - 1.0
                return clamp(torch.stack([c[idx % g], c[idx // g]], -1), b["content"])
            own = ep._episode(b, m, draw, all_cues=K, heatmap=False)[1]
            if extra:
                own_all.append(own.float())
            d = deg_of[b["img"]].to(self.device)[:, None]
            amp.append(((own[:, 1:] - own[:, :-1]).norm(dim=-1) * d).flatten())
            hf = b["fix"][:, :m]
            ok = torch.arange(1, m, device=self.device)[None] < S["length"][rows].to(self.device)[:, None]
            amp_h.append(((hf[:, 1:] - hf[:, :-1]).norm(dim=-1) * d)[ok])
        g = int(round(maps["frac"].shape[-1] ** 0.5))
        if role == "calibration":
            self._fit_inputs = self._calibration_inputs(torch.cat(lp_all), torch.cat(cell_all), torch.cat(img_of), maps, g)
            return {}
        ig, ll, H, img_of = (torch.cat(v) for v in (ig, ll, H, img_of))
        hum = maps[s]["human"]
        used = torch.unique(S["image"])
        Hh = -(hum[used] * hum[used].clamp_min(1e-30).log()).sum(-1)
        out = {f"ig_{s}": _image_average(ig, img_of), f"ll_{s}": _image_average(ll, img_of),
               f"entropy_{s}": float(H.mean()), f"entropy_human_{s}": float(Hh.mean()),
               f"sacc_len_{s}": float(torch.cat(amp).mean()), f"sacc_len_human_{s}": float(torch.cat(amp_h).mean())}
        if not extra:
            return out
        if self._fit_inputs is None:
            raise ValueError("a fit/score cache scores its 'tp' part with a calibration fitted on its 'fit' part: missing")
        score = self._calibration_inputs(torch.cat(lp_all), torch.cat(cell_all), img_of, maps, g)
        score |= {"cb_lp": torch.cat(cb_all).cpu(), "ig": ig.cpu(), "s": s,
                  "prefix": "" if prompt_type is None else f"{prompt_type}/"}
        self._pending.append((out, {"fit": self._fit_inputs, "score": score}))  # fitted in __call__
        st = saccade_stats(torch.cat(own_all).cpu(), S["fix"][:, :self.sample_fixations], S["length"], S["bbox"],
                           2.0 / g)
        out.update({f"{k}_{s}": v for k, v in st.items()})  # in place: the queued calibration refers to `out`
        return out

    def _calibration_inputs(self, logp: Tensor, cell: Tensor, img: Tensor, maps: dict, g: int) -> dict:
        """The policy's maps as density per content cell, the next fixations' (row, col) in the content cells, image
        ids and pysaliency's initial blur, as CPU tensors (for :func:`_calib_job`)."""
        r, c = _content_box(maps["frac"], g)
        frac = maps["frac"].to(logp.device)[img]
        sal = (logp.exp() / frac.clamp_min(1e-12)).reshape(-1, g, g)[:, r, c]  # density per cell, content only
        rc = torch.stack([cell // g - r.start, cell % g - c.start], -1)
        if bool(((rc < 0) | (rc[:, :1] >= sal.shape[1]) | (rc[:, 1:] >= sal.shape[2])).any()):
            raise ValueError("a human fixation's cell lies outside the content cells")
        blur = 20.0 * sal.shape[2] / float(self.data["hw"][0][1])  # pysaliency's initial 20 px, in content cells
        return {"sal": sal.detach().cpu(), "rc": rc.cpu(), "img": img.cpu(), "blur": blur}

    @staticmethod
    def _logp(scores: Tensor, logfrac: Tensor, K: int) -> Tensor:
        """log p(cell) = log_softmax(scores + log(pixels in cell)) [B, n, G*G]; ``K`` cues: scores [B, n, K, G*G],
        the equal-weight mixture of the per-cue p (cells off the image: -inf)."""
        if K:
            return torch.logsumexp(torch.log_softmax(scores.float() + logfrac[:, None, None], -1), 2) - math.log(K)
        return torch.log_softmax(scores.float() + logfrac[:, None], -1)


def _snapshot(model: Any, joint: Any, device: torch.device):
    """A function that restores the RNG streams and train/eval modes the evaluation may touch."""
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    gens = {}  # every generator the policy's selectors hold (the FULL anchor goes through the random fallback)
    for sel in (joint.policy_selector, getattr(joint.policy_selector, "fallback", None),
                getattr(joint, "random_selector", None)):
        g = getattr(sel, "generator", None)
        if isinstance(g, torch.Generator):
            gens[id(g)] = (g, g.get_state())
    modes = [(m, m.training) for m in (*model.modules(), *joint.scorer.modules())]

    def restore():
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        for g, st in gens.values():
            g.set_state(st)
        for m, t in modes:
            m.training = t
    return restore


# --- CLI: build the cache ----------------------------------------------------------------------------------------

@dataclass
class BuildConfig:
    out: Path
    """Where to write the cache (.pt)."""
    scene_size: int = 512
    """The training scene (search: ``SearchConfig.scene_size``)."""
    display_frame: str = "1680x1050"
    """The run task's ``display_frame`` (search: 1680x1050; distill/ade20k/in1k: scene)."""
    part: str = "validation"
    """``validation``: the original cache (COCO-Search18 TP / TA + COCO-FreeView validation, ``build``).
    ``fit_score``: the training-time cache of Jonathan's decisions (12-07/08; ``build_fit_score``): scored on
    COCO-Search18 split1 VALID target present, the calibration fitted on split1 TRAIN target present."""
    n_images: int = 12
    """``validation``: images per COCO-Search18 condition (each with ~10 COCO-Search18 and ~10 FreeView scanpaths)."""
    n_stimuli: int = 100
    """``fit_score``: stimuli (distinct pictures) per part."""
    per_stimulus: int = 5
    """``fit_score``: scanpaths per stimulus (100 x 5 = 500 per part)."""
    seed: int = 0
    data_location: Path | None = None
    """pysaliency's dataset location; default $SCANPATH_DATA_DIR."""
    fit_dir: Path | None = None
    """The centre-bias fits the full evaluation uses (centre_bias_fit_<dataset>.json); default
    $LOGS_DIR/scanpath_eval/baselines."""


def main(argv: list[str] | None = None) -> None:
    import json
    import os

    import tyro

    from .data import load_dataset, parse_display_frame
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    c = tyro.cli(BuildConfig, args=argv)
    loc = c.data_location or Path(os.environ["SCANPATH_DATA_DIR"])
    fits = c.fit_dir or Path(os.environ["LOGS_DIR"]) / "scanpath_eval" / "baselines"
    if c.part == "fit_score":
        fit = json.loads((fits / "centre_bias_fit_coco_search18.json").read_text())
        cache = build_fit_score(load_dataset("coco_search18", "train", location=loc),
                                load_dataset("coco_search18", "validation", location=loc), fit=fit,
                                scene=c.scene_size, frame=parse_display_frame(c.display_frame),
                                n_stimuli=c.n_stimuli, per_stimulus=c.per_stimulus, seed=c.seed)
        c.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, c.out)
        log.info("wrote %s", c.out)
        return
    fit = {d: json.loads((fits / f"centre_bias_fit_{d}.json").read_text()) for d in ("coco_search18", "coco_freeview")}
    cache = build(load_dataset("coco_search18", "validation", location=loc),
                  load_dataset("coco_freeview", "validation", location=loc), fit_cs18=fit["coco_search18"],
                  fit_fv=fit["coco_freeview"], scene=c.scene_size, frame=parse_display_frame(c.display_frame),
                  n_images=c.n_images, seed=c.seed)
    c.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, c.out)
    log.info("wrote %s", c.out)


if __name__ == "__main__":
    main()

__all__ = ["BuildConfig", "HumanEval", "build", "build_fit_score", "calibrated_log_probs", "fit_calibration", "main",
           "saccade_stats"]

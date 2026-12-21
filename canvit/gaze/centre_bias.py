"""The image-independent prior of a scanpath set: a KDE of the TRAINING pictures' fixations in relative picture
coordinates, mixed with a uniform part; bandwidth and mixture chosen by cross-validation over the training pictures."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pysaliency
from pysaliency.datasets import as_stimulus
from scipy.ndimage import gaussian_filter, map_coordinates

from canvit.scanpath.models import _pixel_cells

BINS = 128
BANDWIDTHS = (0.01, 0.016, 0.025, 0.04, 0.063, 0.1)
UNIFORM = (0.001, 0.01, 0.03, 0.1)


def _density(hist: np.ndarray, bandwidth: float, eps: float) -> np.ndarray:
    """[BINS, BINS] density with mean 1 (kernel mass leaving the picture is renormalised away)."""
    d = gaussian_filter(hist.astype(np.float64), bandwidth * BINS, mode="constant")
    return (1 - eps) * d / d.mean() + eps


class CentreBias(pysaliency.Model):
    """``rel`` [N, 2] relative (x, y) in [0, 1) of the training fixations, ``picture`` [N] their picture."""

    def __init__(self, rel: np.ndarray, picture: np.ndarray, *, folds: int = 5, seed: int = 0):
        super().__init__()
        self.caching = False
        ij = np.clip((rel * BINS).astype(int), 0, BINS - 1)
        pics = np.unique(picture)
        fold = np.random.default_rng(seed).permutation(len(pics))[np.searchsorted(pics, picture)] % folds
        hists = np.stack([np.histogram2d(ij[fold == f, 1], ij[fold == f, 0], bins=BINS, range=[[0, BINS]] * 2)[0]
                          for f in range(folds)])
        total = hists.sum(0)
        score = {(b, e): sum((hists[f] * np.log2(_density(total - hists[f], b, e))).sum() for f in range(folds))
                 / total.sum() for b in BANDWIDTHS for e in UNIFORM}
        (self.bandwidth, self.eps), self.cv_bits = max(score.items(), key=lambda kv: kv[1])
        self.density = _density(total, self.bandwidth, self.eps)

    @lru_cache(maxsize=32)  # noqa: B019 -- a handful of picture sizes, one instance per set
    def pixel_log_density(self, h: int, w: int) -> np.ndarray:
        """[h, w] log density over the pixels of an h x w picture (sums to 1)."""
        y, x = ((np.arange(n) + 0.5) / n * BINS - 0.5 for n in (h, w))
        yy, xx = np.meshgrid(y, x, indexing="ij")
        d = map_coordinates(self.density, [yy, xx], order=1, mode="nearest")
        return np.log(d / d.sum())

    @lru_cache(maxsize=32)  # noqa: B019
    def cell_log_prob(self, h: int, w: int, scene: int, grid: int) -> np.ndarray:
        """[grid * grid] log probability of each scene cell for an h x w picture (-inf: no picture pixel in it)."""
        cell, _ = _pixel_cells(h, w, scene, grid)
        p = np.bincount(cell.ravel(), weights=np.exp(self.pixel_log_density(h, w)).ravel(), minlength=grid * grid)
        with np.errstate(divide="ignore"):
            return np.log(p)

    def _log_density(self, stimulus):
        h, w = as_stimulus(stimulus).size
        return self.pixel_log_density(int(h), int(w))


def _cell_log_prob(density: np.ndarray, h: int, w: int, scene: int, grid: int) -> np.ndarray:
    """CentreBias.cell_log_prob for any [BINS, BINS] density."""
    y, x = ((np.arange(n) + 0.5) / n * BINS - 0.5 for n in (h, w))
    yy, xx = np.meshgrid(y, x, indexing="ij")
    d = map_coordinates(density, [yy, xx], order=1, mode="nearest")
    cell, _ = _pixel_cells(h, w, scene, grid)
    p = np.bincount(cell.ravel(), weights=(d / d.sum()).ravel(), minlength=grid * grid)
    with np.errstate(divide="ignore"):
        return np.log(p)


class LeaveOnePictureOut:
    """Centre bias of a set without training pictures (a test-only set such as OSIE): for picture p, the KDE of the fixations on
    all OTHER pictures of the set. Bandwidth and uniform part are chosen once, by CentreBias's picture-grouped cross-validation."""

    per_picture = True

    def __init__(self, rel: np.ndarray, picture: np.ndarray):
        cb = CentreBias(rel, picture)
        self.bandwidth, self.eps, self.cv_bits = cb.bandwidth, cb.eps, cb.cv_bits
        ij = np.clip((rel * BINS).astype(int), 0, BINS - 1)
        self._ij, self._picture = ij, picture
        self._total = np.histogram2d(ij[:, 1], ij[:, 0], bins=BINS, range=[[0, BINS]] * 2)[0]

    def density(self, picture: int) -> np.ndarray:
        own = self._ij[self._picture == picture]
        hist = self._total - np.histogram2d(own[:, 1], own[:, 0], bins=BINS, range=[[0, BINS]] * 2)[0]
        return _density(hist, self.bandwidth, self.eps)

    @lru_cache(maxsize=2048)  # noqa: B019 -- one instance per set
    def cell_log_prob(self, h: int, w: int, scene: int, grid: int, picture: int) -> np.ndarray:
        return _cell_log_prob(self.density(picture), h, w, scene, grid)

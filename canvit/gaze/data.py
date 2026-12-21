"""Scanpaths of the pool as training samples: ``canvit.scanpath.data.ScanpathDataset`` plus the set, the picture, the
glimpse places and the target cells."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from canvit.gaze.centre_bias import CentreBias, LeaveOnePictureOut
from canvit.gaze.pool import SPLITS
from canvit.scanpath.data import ScanpathDataset, clip_to_stimuli, pixel_to_scene
from canvit.scanpath.models import _pixel_cells

GRID = 32


class GazeSet:
    """One set of the pool (pysaliency stimuli + scanpaths) with its split, and the centre bias of its training
    pictures (a set without any, e.g. the test-only OSIE: leave one picture out over all its pictures)."""

    def __init__(self, pool: Path, name: str):
        import pysaliency
        self.name = name
        self.stimuli = pysaliency.read_hdf5(str(Path(pool) / name / "stimuli.hdf5"))
        self.stimuli.cached = False
        fixations = pysaliency.read_hdf5(str(Path(pool) / name / "fixations.hdf5"))
        self.fixations, _ = clip_to_stimuli(self.stimuli, fixations)
        a = self.fixations.scanpaths.scanpath_attributes
        self.split, self.picture = np.asarray(a["split"]).astype(int), np.asarray(a["picture"]).astype(int)
        self.order = np.asarray(a["order"], float)
        self.subject = np.asarray(self.fixations.scanpaths.subject).astype(int)
        self.length = np.asarray(self.fixations.scanpaths.length).astype(int)

    def indices(self, split: str, fraction: float = 1.0) -> np.ndarray:
        return np.flatnonzero((self.split == SPLITS.index(split)) & (self.order < fraction))

    def xy(self, i: int, n: int) -> np.ndarray:
        """[<= n, 2] the first fixations of scanpath i, in picture pixels."""
        sp, n = self.fixations.scanpaths, min(n, self.length[i])
        return np.stack([sp.xs[i][:n], sp.ys[i][:n]], -1).astype(np.float64)

    def size(self, i: int) -> tuple[int, int]:
        h, w = self.stimuli.sizes[int(self.fixations.scanpaths.n[i])][:2]
        return int(h), int(w)

    def centre_bias(self, max_fixations: int, fraction: float = 1.0) -> CentreBias | LeaveOnePictureOut:
        """From the training pictures; a set without any (test-only, e.g. OSIE): leave one picture out over all its pictures."""
        train = self.indices("train", fraction)
        rel, pic = [], []
        for i in train if len(train) else range(len(self.split)):
            h, w = self.size(i)
            xy = self.xy(i, max_fixations)[1:]  # fixation 0 is never predicted
            rel.append(xy / (w, h))
            pic.append(np.full(len(xy), self.picture[i]))
        return (CentreBias if len(train) else LeaveOnePictureOut)(np.concatenate(rel), np.concatenate(pic))


class GazeDataset(Dataset):
    """The scanpaths ``indices`` of one set. ``places`` = where the glimpses land (scene (x, y)), ``cell`` = the target
    cell of every fixation (row * GRID + column; the cell of the pixel it fell on, as ``canvit.scanpath`` scores it)."""

    def __init__(self, data: GazeSet, indices: np.ndarray, *, set_id: int, scene_size: int, max_fixations: int,
                 start: str, glimpses: str):
        self.data, self.indices, self.set_id = data, np.asarray(indices), set_id
        self.base = ScanpathDataset(data.stimuli, data.fixations, scene_size=scene_size)
        self.scene, self.max_fix, self.start, self.glimpses = scene_size, max_fixations, start, glimpses

    def __len__(self) -> int:
        return len(self.indices)

    def donor(self, i: int) -> int:
        """A scanpath of the same split on another picture that is at least as long (fixed per scanpath)."""
        d, need = self.data, min(self.data.length[i], self.max_fix)
        ok = self.indices[(d.length[self.indices] >= need) & (d.picture[self.indices] != d.picture[i])]
        return int(np.random.default_rng(int(i)).choice(ok))

    def __getitem__(self, k: int) -> dict:
        i = int(self.indices[k])
        s = self.base[i]
        hw = self.data.size(i)
        px = self.data.xy(i, self.max_fix)
        L = len(px)
        fix = s["fix"][:L]
        places = fix.clone()
        if self.glimpses == "other_picture":
            j = self.donor(i)
            jh, jw = self.data.size(j)
            rel = self.data.xy(j, L) / (jw, jh) * (hw[1], hw[0])
            places[1:] = pixel_to_scene(torch.tensor(rel[1:], dtype=torch.float32), hw=hw, scene=self.scene)
        if self.start == "centre":
            places[0] = 0.0
        cell = _pixel_cells(*hw, self.scene, GRID)[0][px[:, 1].astype(int), px[:, 0].astype(int)]
        return s | {"fix": fix, "places": places, "cell": torch.from_numpy(cell), "n_fix": torch.tensor(L),
                    "mirror": torch.tensor(False),
                    "set": torch.tensor(self.set_id), "picture": torch.tensor(int(self.data.picture[i])),
                    "subject": torch.tensor(int(self.data.subject[i]))}


def mirror_sample(s: dict) -> dict:
    """The sample seen in a mirror: scene x -> -x for the image, fixations, places and content box, cell column c ->
    GRID - 1 - c (the scene grid is symmetric, so this is the mirrored fixation's own cell)."""
    def flip_x(xy: Tensor) -> Tensor:
        return torch.stack([-xy[..., 0], xy[..., 1]], -1)
    x0, y0, x1, y1 = s["content"].unbind(-1)
    cell = s["cell"]
    cell = torch.where(cell >= 0, cell // GRID * GRID + (GRID - 1 - cell % GRID), cell)
    return s | {"image": s["image"].flip(-1), "fix": flip_x(s["fix"]), "places": flip_x(s["places"]),
                "content": torch.stack([-x1, y0, -x0, y1], -1), "cell": cell, "mirror": torch.tensor(True)}


class Mirrored(Dataset):
    """Index k < n: sample k of ``base``; k >= n: sample k - n, mirrored (``EpochOrder(mirror=True)`` picks them)."""

    def __init__(self, base: Dataset):
        self.base, self.n = base, len(base)

    def __len__(self) -> int:
        return 2 * self.n

    def __getitem__(self, k: int) -> dict:
        return mirror_sample(self.base[k - self.n]) if k >= self.n else self.base[k]


class EpochOrder(Sampler[int]):
    """Shuffled indices of one epoch per iteration; each epoch's order depends only on (seed, epoch). A run resumed at
    ``start_step`` therefore sees the batches the uninterrupted run would have seen from there on. ``mirror``: each
    index k becomes k + n with probability 1/2 (``Mirrored``), the coins drawn after the order from the same generator."""

    def __init__(self, n: int, *, batch_size: int, seed: int, start_step: int = 0, mirror: bool = False):
        self.n, self.seed, self.mirror = n, seed, mirror
        self.epoch, skip = divmod(start_step, n // batch_size)  # the loader drops the last incomplete batch
        self.skip = skip * batch_size

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        order = rng.permutation(self.n)
        if self.mirror:
            order = order + self.n * rng.integers(0, 2, self.n)
        order = order[self.skip:]
        self.epoch, self.skip = self.epoch + 1, 0
        yield from order.tolist()


def collate(batch: list[dict]) -> dict:
    """Stack; pad ``fix`` / ``places`` with the last fixation and ``cell`` with -1 to the longest scanpath."""
    L = max(int(s["n_fix"]) for s in batch)
    out = {k: torch.stack([s[k] for s in batch]) for k in batch[0] if k not in ("fix", "places", "cell")}
    for k in ("fix", "places"):
        out[k] = torch.stack([torch.cat([s[k], s[k][-1:].expand(L - len(s[k]), -1)]) for s in batch])
    out["cell"] = torch.stack([torch.cat([s["cell"], s["cell"].new_full((L - len(s["cell"]),), -1)]) for s in batch])
    return out

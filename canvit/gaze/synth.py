"""Synthetic scanpaths for the ``gaze`` task: a trained policy's OWN scanpaths on a folder of pictures, written as a pool
set (the format of ``canvit.gaze.pool``), to pretrain the gaze model on before human scanpaths (Valentin's recipe with
our policy; canvit_claude/canvit/human_gaze/synthetic_pretraining_plan.md).

    python -m canvit.gaze.synth sample <policy .pt> <picture folder> <pool dir> <set> [--paths 4] [--length 16]
        [--val 1000] [--seed 0] [--exclude <file of picture paths>] [--limit N] [--batch 64] [--workers 8]
    python -m canvit.gaze.synth shuffle <pool dir> <set> <new set> [--seed 0]

``sample``: per picture ``paths`` scanpaths of ``length`` fixations, fixation 0 at the picture centre, fixation t >= 1 a
cell drawn from softmax(policy scores + log pixels of the picture in the cell), at the cell's centre
(``PolicyEpisode.sample`` at temperature 1, as the policy was trained). ``val`` pictures (chosen by ``seed``) form the
val split, the rest train; no test split. ``subject`` = the path's index on its picture. Times are a placeholder
(0, 1, 2, ...): the gaze task reads none.

``shuffle``: the control without picture content. Every scanpath of ``set`` is moved to another picture of the same split
(a seeded derangement of the pictures), in coordinates relative to the picture's width and height.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from canvit.gaze.pool import _write

log = logging.getLogger(__name__)
RETINA = "cmf0.75_res65_cps6"  # the gaze task's retina (GazeConfig.retina)
SUFFIXES = (".jpg", ".jpeg", ".png", ".JPEG", ".JPG", ".PNG")


def list_pictures(folder: Path, exclude: Path | None = None, limit: int | None = None) -> list[str]:
    """Sorted absolute paths of the pictures under ``folder`` (recursive), minus those listed in ``exclude``."""
    files = sorted(str(p.resolve()) for p in folder.rglob("*") if p.suffix in SUFFIXES)
    if exclude is not None:
        drop = {str(Path(line).resolve()) for line in exclude.read_text().split()}
        files = [f for f in files if f not in drop]
    return files[:limit] if limit else files


def val_pictures(n: int, n_val: int, seed: int) -> np.ndarray:
    """[n] bool: the val pictures."""
    val = np.zeros(n, bool)
    val[np.random.default_rng(seed).choice(n, n_val, replace=False)] = True
    return val


def order_in_split(split: np.ndarray, seed: int) -> np.ndarray:
    """[n] rank of each picture within its split, evenly spaced in [0, 1) (pool's ``order``)."""
    order = np.zeros(len(split))
    rng = np.random.default_rng(seed)
    for s in np.unique(split):
        pics = np.flatnonzero(split == s)
        rng.shuffle(pics)
        order[pics] = (np.arange(len(pics)) + 0.5) / len(pics)
    return order


def sample(ckpt: str, folder: str, pool: str, name: str, *, paths: int = 4, length: int = 16, val: int = 1000,
           seed: int = 0, exclude: str | None = None, limit: int | None = None, batch: int = 64,
           workers: int = 8) -> None:
    import pysaliency
    import torch
    from pysaliency.datasets import ScanpathFixations, Scanpaths

    from canvit.scanpath.canvit_models import PolicyEpisode, sample_scanpaths
    from canvit.scanpath.data import ScanpathDataset, collate_scanpath

    out = Path(pool).resolve() / name
    if out.exists():
        raise SystemExit(f"{out} exists; delete it to rebuild")
    files = list_pictures(Path(folder), Path(exclude) if exclude else None, limit)
    stimuli = pysaliency.FileStimuli(files, cached=False)
    log.info("%d pictures, %d scanpaths of %d fixations", len(files), len(files) * paths, length)
    hw = np.array([s[:2] for s in stimuli.shapes], float)
    n = np.repeat(np.arange(len(files)), paths)
    dummy = ScanpathFixations(Scanpaths(  # centre fixations: only n, the picture and the length matter to sampling
        xs=[np.full(length, hw[i, 1] / 2) for i in n], ys=[np.full(length, hw[i, 0] / 2) for i in n],
        ts=[np.arange(length)] * len(n), n=n, subject=np.tile(np.arange(paths), len(files))))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ep = PolicyEpisode.load(Path(ckpt), device=dev, need_policy=True)
    patcher = getattr(ep.model, "canvit", ep.model).patcher
    if patcher.fixed_retina is None:
        patcher.fix_retina(patcher.retina_names.index(RETINA))
    assert patcher.retina_names[patcher.fixed_retina] == RETINA
    scene = ep.task.cfg.scene_size if hasattr(ep.task.cfg, "scene_size") else 512
    ds = ScanpathDataset(stimuli, dummy, scene_size=scene)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, collate_fn=collate_scanpath)
    smp = sample_scanpaths(ep, loader, temperature=1.0, seed=seed)
    assert (smp["scanpath"] == np.arange(len(n))).all() and np.isfinite(smp["xs"]).all()
    log.info("sampled %d scanpaths", len(n))

    split = np.where(val_pictures(len(files), val, seed), 1, 0)
    order = order_in_split(split, seed)
    rows = {"xs": list(smp["xs"]), "ys": list(smp["ys"]), "n": n.tolist(), "subject": dummy.scanpaths.subject.tolist()}
    extra = {"picture": n.tolist(), "split": split[n].tolist(), "order": order[n].tolist()}
    _write(out, files, rows, extra)
    record = {"policy": str(Path(ckpt).resolve()), "pictures": str(Path(folder).resolve()), "n_pictures": len(files),
              "exclude": exclude, "paths": paths, "length": length, "val_pictures": val, "seed": seed,
              "temperature": 1.0, "start": "picture centre", "place": "cell centre (32 x 32 grid)", "retina": RETINA,
              "provenance": ep.provenance}
    (out / "synth.json").write_text(json.dumps(record, indent=1, default=str))
    print(json.dumps(saccade_stats(smp["xs"], smp["ys"], hw[n]), indent=1))


def derangement(k: int, rng: np.random.Generator) -> np.ndarray:
    """A random permutation of range(k) without fixed points (k >= 2)."""
    while True:
        p = rng.permutation(k)
        if not (p == np.arange(k)).any():
            return p


def shuffled(xs: list, ys: list, n: np.ndarray, split: np.ndarray, hw: np.ndarray, seed: int) -> tuple[list, list, np.ndarray]:
    """Every scanpath moved to another picture of its split (pictures permuted without fixed points within each split),
    in relative coordinates. ``hw`` [pictures, 2]; returns the new xs, ys and picture index per scanpath."""
    rng = np.random.default_rng(seed)
    target = np.arange(len(hw))
    pic_split = np.full(len(hw), -1)
    pic_split[n] = split
    for s in np.unique(split):
        pics = np.flatnonzero(pic_split == s)
        target[pics] = pics[derangement(len(pics), rng)]
    new_n = target[n]
    sx, sy = hw[new_n, 1] / hw[n, 1], hw[new_n, 0] / hw[n, 0]
    return [np.asarray(x) * a for x, a in zip(xs, sx)], [np.asarray(y) * b for y, b in zip(ys, sy)], new_n


def shuffle(pool: str, name: str, new: str, *, seed: int = 0) -> None:
    import pysaliency
    src, out = Path(pool).resolve() / name, Path(pool).resolve() / new
    if out.exists():
        raise SystemExit(f"{out} exists; delete it to rebuild")
    stimuli = pysaliency.read_hdf5(str(src / "stimuli.hdf5"))
    sp = pysaliency.read_hdf5(str(src / "fixations.hdf5")).scanpaths
    a = sp.scanpath_attributes
    n, split = np.asarray(sp.n).astype(int), np.asarray(a["split"]).astype(int)
    L = np.asarray(sp.length).astype(int)
    hw = np.array([s[:2] for s in stimuli.shapes], float)
    xs, ys, new_n = shuffled([sp.xs[i][:L[i]] for i in range(len(n))], [sp.ys[i][:L[i]] for i in range(len(n))],
                             n, split, hw, seed)
    order = np.asarray(a["order"], float)
    pic_order = np.zeros(len(hw))
    pic_order[n] = order  # the TARGET picture's rank within its split
    rows = {"xs": xs, "ys": ys, "n": new_n.tolist(), "subject": np.asarray(sp.subject).astype(int).tolist()}
    extra = {"picture": new_n.tolist(), "split": split.tolist(), "order": pic_order[new_n].tolist(),
             "source_picture": n.tolist()}
    _write(out, [str(Path(f).resolve()) for f in stimuli.filenames], rows, extra)
    (out / "synth.json").write_text(json.dumps({"shuffled_from": str(src), "seed": seed}, indent=1))
    print(json.dumps(saccade_stats(np.stack(xs), np.stack(ys), hw[new_n]), indent=1))


def saccade_stats(xs: np.ndarray, ys: np.ndarray, hw: np.ndarray, grid: int = 64) -> dict:
    """Valentin's table (``make_datacards_argmax.py``, re-implemented from its caption): mean saccade amplitude and
    distance from the centre as a fraction of the picture side (x / width, y / height), share of fixations 5-15 that
    land in a grid x grid cell visited before, share of paths ending in a cycle (period <= 4, >= 2 periods).
    ``xs``, ``ys`` [N, L] pixels, ``hw`` [N, 2]."""
    rx, ry = xs / hw[:, 1:2], ys / hw[:, 0:1]
    amp = np.hypot(np.diff(rx, axis=1), np.diff(ry, axis=1))
    dist = np.hypot(rx - .5, ry - .5)[:, 1:]
    cell = np.clip((ry * grid).astype(int), 0, grid - 1) * grid + np.clip((rx * grid).astype(int), 0, grid - 1)
    L = cell.shape[1]
    revisit = [cell[i, t] in cell[i, :t] for i in range(len(cell)) for t in range(5, min(L, 16))]
    cycle = 0
    for row in cell:
        for p in range(1, 5):
            if L >= 2 * p and (row[L - 2 * p:L - p] == row[L - p:]).all():
                cycle += 1
                break
    return {"paths": len(xs), "amplitude": round(float(amp.mean()), 3), "distance_from_centre": round(float(dist.mean()), 3),
            "revisit_5_15_percent": round(100 * float(np.mean(revisit)), 1) if revisit else None,
            "ends_in_cycle_percent": round(100 * cycle / len(cell), 1)}


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    for a in ("ckpt", "folder", "pool", "name"):
        s.add_argument(a)
    for a, d in (("--paths", 4), ("--length", 16), ("--val", 1000), ("--seed", 0), ("--batch", 64), ("--workers", 8)):
        s.add_argument(a, type=int, default=d)
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--exclude", default=None)
    h = sub.add_parser("shuffle")
    for a in ("pool", "name", "new"):
        h.add_argument(a)
    h.add_argument("--seed", type=int, default=0)
    args = vars(p.parse_args(argv))
    cmd = args.pop("cmd")
    if cmd == "sample":
        sample(args.pop("ckpt"), args.pop("folder"), args.pop("pool"), args.pop("name"), **args)
    else:
        shuffle(args.pop("pool"), args.pop("name"), args.pop("new"), **args)


if __name__ == "__main__":
    main()

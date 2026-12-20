"""Build the free-viewing scanpath pool the ``gaze`` task trains and tests on.

    python -m canvit.gaze.pool <human_scanpaths>/_pysaliency <out dir>

One folder per set (``stimuli.hdf5``, ``fixations.hdf5``; pysaliency format, pictures referenced where they lie), and
``splits.json`` (the readable list). Every scanpath carries, as pysaliency scanpath attributes:

- ``picture``: the picture's group. Pictures that must not be separated share one: the mirrored and the normal version,
  and near-duplicates. Splits are by group, and averages over pictures / bootstraps are over groups.
- ``split``: 0 train, 1 val, 2 test.
- ``order``: in [0, 1), the group's rank within its split; ``order < f`` is a fixed fraction f of the split's pictures
  (the same share of every stratum; smaller fractions are nested in larger ones).

What goes in (checked against Wilming et al. 2017, PMC5283059, and by eye; canvit_claude/canvit/human_gaze/):

- AVS (``AVS_ONSET``: fixation 0 = the one running at picture onset) without the COCO-Search18 pictures.
- WILMING: first views of the unfiltered picture without an extra stimulus (``wilming_clean``). Mirrored trials get
  the mirrored picture as their own stimulus and the gaze as it was on the screen (the converter had flipped it back).
- OSIE: test only, without 1625 (a COCO-Search18 picture).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
FRACTIONS = (0.8, 0.1, 0.1)
SEED = 0
# Same picture or same scene shot twice: DINOv3 CLS cosine >= .90 or found by the gradient check, all looked at.
NEAR_DUPLICATES = {
    "AVS": [(170327, 348951), (239828, 501700), (553446, 84174), (338501, 450903), (144394, 73671), (478525, 549044),
            (105671, 32516)],
    "WILMING": [("14/301", "14/519"), ("14/54", "14/6")],
    "OSIE": [(1279, 1374)],
}


def wilming_clean(attrs: dict[str, np.ndarray], studies: list[str]) -> np.ndarray:
    """[N] bool: Baseline, Bias, EEG, Head Fixed (free viewing), and the first presentation of Memory I / II."""
    study = np.array(studies)[np.asarray(attrs["study"]).astype(int)]
    first = np.asarray(attrs["iteration"], float) == 1
    return (np.isin(study, ["Baseline", "Bias", "EEG"]) | (np.isin(study, ["Memory I", "Memory II"]) & first)
            | ((study == "Head Fixed") & (np.nan_to_num(np.asarray(attrs["guided_viewing"], float)) == 0)))


def assign_splits(strata: dict[int, str], *, seed: int = SEED, fractions=FRACTIONS) -> dict[int, tuple[int, float]]:
    """``{picture group: stratum}`` -> ``{group: (split, order)}``: each stratum's groups are shuffled and cut at
    ``fractions``; ``order`` = the rank within the split, evenly spaced in [0, 1)."""
    rng = np.random.default_rng(seed)
    out = {}
    cuts = np.cumsum((0.0, *fractions))
    for s in sorted(set(strata.values())):
        groups = np.array(sorted(g for g, v in strata.items() if v == s))
        rng.shuffle(groups)
        edge = np.round(cuts * len(groups)).astype(int)
        for k in range(len(fractions)):
            part = groups[edge[k]:edge[k + 1]]
            for r, g in enumerate(part):
                out[int(g)] = (k, (r + 0.5) / len(part))
    return out


def _groups(names: list[str], pairs) -> np.ndarray:
    """[N] group index per picture: its own index, or the smallest one among its near-duplicates."""
    g = np.arange(len(names))
    at = {n: i for i, n in enumerate(names)}
    for a, b in pairs:
        if str(a) in at and str(b) in at:
            i, j = g[at[str(a)]], g[at[str(b)]]
            g[np.isin(g, (i, j))] = min(i, j)
    return g


def _write(out: Path, files: list[str], rows: dict[str, list], extra: dict[str, list]) -> None:
    import pysaliency
    from pysaliency.datasets import ScanpathFixations, Scanpaths
    out.mkdir(parents=True)
    fix = ScanpathFixations(Scanpaths(
        xs=rows["xs"], ys=rows["ys"], ts=[np.arange(len(x)) for x in rows["xs"]], n=rows["n"], subject=rows["subject"],
        scanpath_attributes={k: np.asarray(v) for k, v in extra.items()}))
    pysaliency.FileStimuli(files).to_hdf5(str(out / "stimuli.hdf5"))
    fix.to_hdf5(str(out / "fixations.hdf5"))


def build_set(name: str, src: Path, out: Path, *, exclude_coco: set[int]) -> dict:
    """One set of the pool; returns its record for ``splits.json``."""
    import pysaliency
    from PIL import Image
    folder = {"AVS": "AVS_ONSET"}.get(name, name)
    stimuli = pysaliency.read_hdf5(str(src / folder / "stimuli.hdf5"))
    sp = pysaliency.read_hdf5(str(src / folder / "fixations.hdf5")).scanpaths
    attrs = sp.scanpath_attributes
    files = [str(Path(f).resolve()) for f in stimuli.filenames]
    names = ["/".join(Path(f).with_suffix("").parts[-2:]) if name == "WILMING" else Path(f).stem for f in files]
    n = np.asarray(sp.n).astype(int)
    keep = np.asarray(sp.length) >= 2  # a scanpath with one fixation has nothing to predict
    left_out = {"fewer than 2 fixations": int((~keep).sum())}
    if name == "AVS":
        drop = np.isin(n, [i for i, s in enumerate(names) if int(s) in exclude_coco])
        left_out["COCO-Search18 pictures"] = int((keep & drop).sum())
        keep &= ~drop
    if name == "OSIE":
        drop = n == names.index("1625")
        left_out["picture 1625 (in COCO-Search18)"] = int((keep & drop).sum())
        keep &= ~drop
    study = np.zeros(len(n), int)
    if name == "WILMING":
        studies = json.loads((src / folder / "meta.json").read_text())["studies"]
        clean = wilming_clean(attrs, studies)
        left_out["not a clean first free view"] = int((keep & ~clean).sum())
        keep &= clean
        study = np.asarray(attrs["study"]).astype(int)
        bad = []
        for i in np.unique(n[keep]):  # truncated files in the release
            try:
                Image.open(files[i]).load()
            except OSError:
                bad.append(i)
        left_out[f"truncated picture files {[names[i] for i in bad]}"] = int((keep & np.isin(n, bad)).sum())
        keep &= ~np.isin(n, bad)
    group = _groups(names, NEAR_DUPLICATES[name])
    # the stratum: the studies that showed the picture (small studies with many views per picture are in every split)
    strata = {int(g): ",".join(map(str, np.unique(study[keep & (group[n] == g)]))) for g in np.unique(group[n[keep]])}
    split = assign_splits(strata) if name != "OSIE" else {g: (2, 0.0) for g in strata}
    mirror = (np.nan_to_num(np.asarray(attrs["mirror"], float)) == 1) if "mirror" in attrs else np.zeros(len(n), bool)
    out_files, at = [], {}
    rows: dict[str, list] = {k: [] for k in ("xs", "ys", "n", "subject")}
    extra: dict[str, list] = {k: [] for k in ("picture", "split", "order", "study", "mirrored", "source_scanpath")}
    for i in np.flatnonzero(keep):
        L, pic, m = int(sp.length[i]), int(n[i]), bool(mirror[i])
        if (pic, m) not in at:
            f = files[pic]
            if m:
                f = str(out / "mirrored" / (names[pic].replace("/", "_") + ".png"))
                Path(f).parent.mkdir(parents=True, exist_ok=True)
                Image.open(files[pic]).convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(f)
            at[(pic, m)] = len(out_files)
            out_files.append(f)
        x = np.asarray(sp.xs[i][:L], float)
        rows["xs"].append(stimuli.sizes[pic][1] - x if m else x)
        rows["ys"].append(np.asarray(sp.ys[i][:L], float))
        rows["n"].append(at[(pic, m)])
        rows["subject"].append(int(sp.subject[i]))
        g = int(group[pic])
        for k, v in zip(extra, (g, *split[g], int(study[i]), int(m), int(i))):
            extra[k].append(v)
    _write(out / name, out_files, rows, extra)
    s, p = np.array(extra["split"]), np.array(extra["picture"])
    rec = {"left_out_scanpaths": left_out,
           "counts": {SPLITS[k]: {"pictures": len(np.unique(p[s == k])), "scanpaths": int((s == k).sum()),
                                  "people": len(np.unique(np.array(rows["subject"])[s == k]))} for k in range(3)},
           "pictures": {SPLITS[k]: [names[g] for g in sorted(split, key=lambda g: split[g][1]) if split[g][0] == k]
                        for k in range(3)}}
    if name == "WILMING":
        st = np.array(extra["study"])
        rec["scanpaths_per_study"] = {studies[j]: {SPLITS[k]: int(((st == j) & (s == k)).sum()) for k in range(3)}
                                      for j in np.unique(st)}
    return rec


def main(src: str, out: str) -> None:
    src_, out_ = Path(src).resolve(), Path(out).resolve()
    if out_.exists():
        raise SystemExit(f"{out_} exists; delete it to rebuild")
    index = json.loads((src_.parent / "coco_search18/image_index.json").read_text())
    coco = {int(Path(r["name"]).stem) for r in index}
    record = {"seed": SEED, "fractions": FRACTIONS,
              "sets": {n: build_set(n, src_, out_, exclude_coco=coco) for n in ("AVS", "WILMING", "OSIE")}}
    (out_ / "splits.json").write_text(json.dumps(record, indent=1))
    for n, r in record["sets"].items():
        print(n, json.dumps({k: v for k, v in r.items() if k != "pictures"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])

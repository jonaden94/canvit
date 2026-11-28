"""Human saccade-length histograms of COCO-Search18, as the policy sees saccades -> canvit/search/human_saccades_cs18.json.

Lengths on the policy's 32x32 fixation grid over the letterboxed scene (scene units: width 2): a fixation is snapped to
its nearest cell, the first saccade starts at the scene centre (t0), later ones at the previous snapped fixation, and the
length is binned to round(d / cell). Correct trials only. Counts [split][present|absent][saccade index 1..6][bin].

    python scripts/build_human_saccades.py <coco_search18 root>
"""
import json
import sys
from pathlib import Path

import numpy as np

GRID, N_IDX = 32, 6
CELL = 2.0 / GRID
N_BINS = 47  # round(2 sqrt(2) / CELL) = 45 at most


def lengths(rec) -> list[float]:
    w, h = 1680.0, 1050.0
    x = np.asarray(rec["X"], float) / w * 2 - 1
    y = (np.asarray(rec["Y"], float) - h / 2) / w * 2  # letterbox: the same unit on both axes
    x, y = x - x[0], y - y[0]  # humans start at the centre up to calibration noise; t0 is exactly there
    snap = lambda v: (np.clip(np.floor((v + 1) / CELL), 0, GRID - 1) + 0.5) * CELL - 1
    sx, sy = np.r_[0.0, snap(x[1:])], np.r_[0.0, snap(y[1:])]
    return list(np.hypot(np.diff(sx), np.diff(sy)))


def main(root: Path) -> None:
    f = root / "fixations"
    load = lambda n: json.loads((f / n).read_text())
    ta = load("coco_search18_fixations_TA_trainval.json")
    data = {"train": {"present": load("coco_search18_fixations_TP_train_split1.json"),
                      "absent": [r for r in ta if r["split"] == "train"]},
            "valid": {"present": load("coco_search18_fixations_TP_valid_split1.json"),
                      "absent": [r for r in ta if r["split"] == "valid"]}}
    out: dict = {"grid": GRID, "source": "COCO-Search18 split1, correct trials", "counts": {}}
    for split, d in data.items():
        for cond, recs in d.items():
            c = np.zeros((N_IDX, N_BINS), int)
            for r in recs:
                if r.get("correct", 1) != 1 or len(r["X"]) < 2:
                    continue
                for t, v in enumerate(lengths(r)[:N_IDX]):
                    c[t, int(round(v / CELL))] += 1
            out["counts"].setdefault(split, {})[cond] = c.tolist()
            print(split, cond, c.sum(1)[:4], "mean length", [round(float((c[t] * np.arange(N_BINS)).sum() / c[t].sum() * CELL), 3)
                                                         for t in range(4)], "share of 0", (c[:3, 0] / c[:3].sum(1)).round(3))
    Path("canvit/search/human_saccades_cs18.json").write_text(json.dumps(out))


main(Path(sys.argv[1]))

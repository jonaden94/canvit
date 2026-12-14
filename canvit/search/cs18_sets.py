"""COCO-Search18 split1 train cut into a SELECTION set and an EXTENDED test (Jonathan, 2026-12-14; record
``canvit_claude/canvit/search/cs18_eval_scheme/README.md``).

Models that never train on COCO-Search18 choose their checkpoint and presence threshold on the selection set; they
are tested on split1 valid (headline) and on the extended test. A trial = (picture, category, ``TP`` / ``TA``).

Rule (fixed; the file ``cs18_sets_split1.json`` next to this module is its output and is never changed):

1. Drop every split1-train trial whose picture is also a split1-valid picture (TP or TA).
2. The remaining train pictures in the order of ``numpy.random.default_rng(SEED).permutation`` of their sorted names.
   A picture goes into the selection set if every one of its trials still fits the quota ``QUOTA`` per
   (category, condition); otherwise into the extended test. Whole pictures move, so no picture is in two sets.

Build: ``python -m canvit.search.cs18_sets <coco_search18 root>`` (writes the file)."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SEED = 0
QUOTA = 36  # trials per (category, condition): 18 x 2 x 36 = 1,296 at most
SETS_FILE = Path(__file__).with_name("cs18_sets_split1.json")
Trial = tuple[str, str, str]  # (picture name, category, "TP" / "TA")


def split1_trials(root: Path) -> dict[str, set[Trial]]:
    """The unique split1 trials of ``train`` and ``valid``, from the fixation files under ``root/fixations``."""
    f = Path(root) / "fixations"
    ta = json.loads((f / "coco_search18_fixations_TA_trainval.json").read_text())
    out = {}
    for part in ("train", "valid"):
        tp = json.loads((f / f"coco_search18_fixations_TP_{part}_split1.json").read_text())
        out[part] = ({(t["name"], t["task"], "TP") for t in tp}
                     | {(t["name"], t["task"], "TA") for t in ta if t["split"] == part})
    return out


def build(root: Path) -> dict:
    """The sets by the module's rule (deterministic)."""
    trials = split1_trials(root)
    valid_pictures = {n for n, _, _ in trials["valid"]}
    dropped = sorted(t for t in trials["train"] if t[0] in valid_pictures)
    by_picture: dict[str, list[Trial]] = defaultdict(list)
    for t in sorted(trials["train"]):
        if t[0] not in valid_pictures:
            by_picture[t[0]].append(t)
    names = sorted(by_picture)
    count: Counter = Counter()
    select, extended = [], []
    for i in np.random.default_rng(SEED).permutation(len(names)):
        ts = by_picture[names[i]]
        need = Counter((c, k) for _, c, k in ts)
        if all(count[key] + m <= QUOTA for key, m in need.items()):
            count.update(need)
            select += ts
        else:
            extended += ts
    return {"rule": __doc__.split("Build:")[0].strip(), "seed": SEED, "quota": QUOTA,
            "select": sorted(select), "extended": sorted(extended), "dropped_on_valid_pictures": dropped}


def load_sets(path: Path = SETS_FILE) -> dict[str, set[Trial]]:
    """{'select': trials, 'extended': trials} from the committed file."""
    d = json.loads(Path(path).read_text())
    return {k: {tuple(t) for t in d[k]} for k in ("select", "extended")}  # type: ignore[misc]


def main(argv: list[str]) -> None:
    d = build(Path(argv[1]))
    SETS_FILE.write_text(json.dumps(d, indent=0) + "\n")
    print(f"{SETS_FILE}: select {len(d['select'])}, extended {len(d['extended'])}, "
          f"dropped on valid pictures {len(d['dropped_on_valid_pictures'])}")


if __name__ == "__main__":
    main(sys.argv)

"""Row 33 (Jonathan 2026-12-14): COCO-Search18 split1 train cut into a selection set and an extended test, the
presence threshold chosen on the selection set, and the in-training COCO-Search18 val on the selection set."""
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from canvit.search.config import SearchConfig
from canvit.search.loss import accuracy_at, best_threshold

from .test_prompt_task import _cfg, _rl, _TinyPromptTask, G

ROOT = SearchConfig().data_root


def test_best_threshold_hand_made():
    y = torch.tensor([False, False, True, True])
    assert best_threshold(torch.tensor([-2.0, -1.0, 1.0, 2.0]), y) == (0.0, 1.0)  # midpoint, all right
    # two cuts reach 3/4 (between 1|2 -> 1.5, between 3|4 -> 3.5): the one closest to 0
    assert best_threshold(torch.tensor([1.0, 3.0, 2.0, 4.0]), y) == (1.5, 0.75)
    assert best_threshold(torch.tensor([5.0, 6.0]), torch.tensor([True, True])) == (4.0, 1.0)  # all present: min - 1
    assert best_threshold(torch.tensor([1.0, 1.0, 1.0, 1.0]), y) == (0.0, 0.5)  # one score: min - 1 vs max + 1, tie
    assert accuracy_at(torch.tensor([-2.0, -1.0, 1.0, 2.0]), y, 1.5) == 0.75  # present iff score > threshold
    assert accuracy_at(torch.tensor([-2.0, -1.0, 1.0, 2.0]), y, 1.0) == 0.75  # equal to it -> absent


needs_data = pytest.mark.skipif(not (ROOT / "fixations").is_dir(), reason=f"COCO-Search18 not at {ROOT}")


@needs_data
def test_sets_file_is_the_rule_and_disjoint():
    """The committed file is what the rule builds; the sets are disjoint by picture, hold no valid picture, cover
    split1 train exactly (with the dropped trials), and the selection set is balanced: 36 per (category, TP/TA)."""
    from collections import Counter

    from canvit.search.cs18_sets import QUOTA, SETS_FILE, build, split1_trials
    d = build(ROOT)
    assert json.loads(SETS_FILE.read_text()) == json.loads(json.dumps(d))  # reproduced exactly
    sel, ext = set(map(tuple, d["select"])), set(map(tuple, d["extended"]))
    drop = set(map(tuple, d["dropped_on_valid_pictures"]))
    tr = split1_trials(ROOT)
    assert sel | ext | drop == tr["train"] and not (sel & ext) and not (drop & (sel | ext))
    valid_pics = {n for n, _, _ in tr["valid"]}
    assert {n for n, _, _ in drop} <= valid_pics and len(drop) == 21
    p_sel, p_ext = {n for n, _, _ in sel}, {n for n, _, _ in ext}
    assert not (p_sel & p_ext) and not ((p_sel | p_ext) & valid_pics)
    c = Counter((cat, k) for _, cat, k in sel)
    assert len(c) == 36 and set(c.values()) == {QUOTA} and len(sel) == 1296 and len(ext) == 3009


@needs_data
def test_select_and_extended_loaders():
    """--cfg.coco-part select / extended read exactly those trials of split1 train; split 2 and training refuse."""
    from canvit.search.cs18_sets import load_sets
    from canvit.search.data import make_search_loaders, make_search_val_loader
    cfg = SearchConfig(dataset="coco_search18", num_workers=0)
    sets = load_sets()
    for part in ("select", "extended"):
        recs = make_search_val_loader(replace(cfg, coco_part=part))[0].dataset.records
        got = {(r.path.name, r.text, "TA" if r.bbox_xywh is None else "TP") for r in recs}
        assert got == sets[part] and len(recs) == len(sets[part])
        with pytest.raises(ValueError, match="split1"):
            make_search_val_loader(replace(cfg, coco_part=part, split=2))
        with pytest.raises(ValueError, match="evaluation"):
            make_search_loaders(replace(cfg, coco_part=part))


def _evaluator(cfg):
    """evaluate(cfg', run_dir) of one tiny model + policy (built once under ``cfg``) under task config ``cfg'``."""
    base = _TinyPromptTask(cfg, rl=_rl(reward="fractional"))
    model, head = base.build_model(torch.device("cpu"))
    joint = base.build_policy(model, device=torch.device("cpu"), canvas_grid=G,
                              generator=torch.Generator().manual_seed(0))

    def evaluate(c, run_dir):
        task = _TinyPromptTask(c, rl=_rl(reward="fractional"))
        task._joint = base._joint  # build_policy's binding
        evaluate.out = task.evaluate(model=model, head=head, val_loader=base.build_val_loader(),
                                     device=torch.device("cpu"), step=0, joint=joint, run_dir=run_dir)
        return json.loads((run_dir / "eval.jsonl").read_text())
    return evaluate


def test_cs18_val_part_select_prefix(tmp_path):
    """--cfg.cs18-val-part select: the in-training COCO-Search18 pass goes under cs18sel/ (same values: the tiny task
    serves one synthetic loader for both), the default since row 35; valid keeps cs18/."""
    cfg = replace(_cfg(visual_share=0.5), eval_policies=("policy",))
    assert cfg.cs18_val_part == "select"
    ev = _evaluator(cfg)
    a = ev(replace(cfg, cs18_val_part="valid"), tmp_path / "a")
    b = ev(cfg, tmp_path / "b")
    assert any(k.startswith("cs18/") for k in a) and not any(k.startswith("cs18sel/") for k in a)
    assert not any(k.startswith("cs18/") for k in b)
    assert {k.replace("cs18/", "cs18sel/", 1): v for k, v in a.items()} == b


def test_presence_threshold_keys(tmp_path):
    """Every eval logs the best-accuracy threshold per cue type (not averaged over types); a given threshold of 0
    reproduces presence_acc (logit > 0); unknown keys are refused."""
    cfg = replace(_cfg(visual_share=0.5), eval_policies=("policy",), eval_cs18=False)
    ev = _evaluator(cfg)
    row = ev(replace(cfg, presence_threshold={"text": 0.0, "visual": 0.0}), tmp_path / "a")
    for ty in ("text", "visual"):
        assert f"{ty}/presence_thr_t2_policy" in row
        assert row[f"{ty}/presence_acc_best_t2_policy"] >= row[f"{ty}/presence_acc_t2_policy"]
        assert row[f"{ty}/presence_acc_thr_t2_policy"] == row[f"{ty}/presence_acc_t2_policy"]
    assert "presence_thr_t2_policy" not in row and "presence_acc_best_t2_policy" in row
    thr_keys = {k for k in row if "presence_thr" in k or "presence_acc_best" in k or "presence_acc_thr" in k}
    assert thr_keys and thr_keys <= set(ev.out)  # also returned (tracker, harness.evaluate's record)
    plain = ev(cfg, tmp_path / "b")
    assert {k: v for k, v in row.items() if "presence_acc_thr" not in k} == plain  # nothing else moves
    with pytest.raises(ValueError, match="unknown keys"):
        ev(replace(cfg, presence_threshold={"txt": 0.0}), tmp_path / "c")

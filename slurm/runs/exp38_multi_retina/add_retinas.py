"""Add retinas to a multi-retina distill checkpoint, for a SEED continuation with more retinas.

A multi-retina patcher has one weight whose shape depends on the number of retinas: FiLM's
per-retina vector ``patcher.conditioner.retina_embed`` [R, hidden]. Everything else (the one
kernel, FiLM's network, the backbone) is shared, and a new retina's sampling geometry is
built from the config. This script appends one row per new retina to ``retina_embed`` and to
its AdamW moments (exp_avg, exp_avg_sq), each a copy of the row of the old retina with the
same cmf_a and resolution ``--copy-res`` (default 65), and writes the new retina list into
``model_config``. The old retinas keep their rows and indices, so the new ones must be
appended in the run's ``--cfg.model.foveated-patcher.retinas`` in the same order.

The output is meant for ``--cfg.seed-ckpt`` + ``--cfg.seed-optimizer`` (weights + AdamW state,
step 0, this run's LR); a full-state ``resume_from`` is not supported (scheduler/data state
are left as they are).

  python slurm/runs/exp38_multi_retina/add_retinas.py SRC DST 0.75 46 4 True 2.2 46 4 True ...
"""
import argparse
import sys
from pathlib import Path

import torch

KEY = "patcher.conditioner.retina_embed"


def parse_retinas(vals: list[str]) -> list[tuple[float, int, int, bool]]:
    assert len(vals) % 4 == 0, "retinas: groups of 4 (cmf_a res cps force)"
    out = []
    for i in range(0, len(vals), 4):
        a, r, c, f = vals[i:i + 4]
        assert f in ("True", "False"), f"force must be True/False, got {f!r}"
        out.append((float(a), int(r), int(c), f == "True"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("retinas", nargs="+", help="new retinas: cmf_a res cps force, repeated")
    ap.add_argument("--copy-res", type=int, default=65)
    args = ap.parse_args()
    assert not args.dst.exists(), f"{args.dst} exists"
    new = parse_retinas(args.retinas)

    p = torch.load(args.src, map_location="cpu", weights_only=False)
    fp = p["model_config"]["canvit"]["foveated_patcher"]
    old = [tuple(r) for r in fp["retinas"]]
    assert not set(new) & set(old), f"already in the checkpoint: {set(new) & set(old)}"
    emb = p["model_state"][KEY]
    R, H = emb.shape
    assert R == len(old), (R, len(old))
    src_rows = []
    for a, _, _, _ in new:
        rows = [i for i, (oa, ores, _, _) in enumerate(old) if oa == a and ores == args.copy_res]
        assert len(rows) == 1, f"cmf_a {a}: {len(rows)} old retinas with res {args.copy_res}"
        src_rows.append(rows[0])
    idx = torch.tensor(src_rows)

    p["model_state"][KEY] = torch.cat([emb, emb[idx]]).contiguous()
    # The AdamW entry of retina_embed: the only state of shape [R, H] (asserted).
    st = p["optimizer_state"]["state"]
    hits = [i for i, s in st.items() if tuple(s["exp_avg"].shape) == (R, H)]
    assert len(hits) == 1, f"optimizer entries of shape {(R, H)}: {hits}"
    s = st[hits[0]]
    for k in ("exp_avg", "exp_avg_sq"):
        s[k] = torch.cat([s[k], s[k][idx]]).contiguous()
    fp["retinas"] = old + new
    note = (f"add_retinas.py: {args.src} + {len(new)} retinas {new}; retina_embed rows {list(range(R, R + len(new)))} "
            f"and their AdamW moments copied from rows {src_rows} (res {args.copy_res}, same cmf_a)")
    p.setdefault("metadata", {})["add_retinas"] = note
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(p, args.dst)
    print(note)
    print("wrote", args.dst, "retinas", len(old), "->", len(old) + len(new))


if __name__ == "__main__":
    sys.exit(main())

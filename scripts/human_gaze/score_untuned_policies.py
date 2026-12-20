"""How much of people's free viewing do policies predict that never saw human data? (exp53, plan R4a)

    python scripts/human_gaze/score_untuned_policies.py logits <name> <out dir>     # GPU, once per policy
    python scripts/human_gaze/score_untuned_policies.py fit <out dir>               # CPU, all policies in the folder

``logits``: a policy's scores at the people's fixations (teacher forcing, as deployed: first glimpse at the picture
centre) for 1,000 training scanpaths and all validation scanpaths of each set. ``fit``: log p(cell) = a * score
+ b * log centre bias - c * distance from the current fixation (per set, fitted on the training scanpaths), with the
terms added one by one, scored on validation as information gain over the centre bias (bits per fixation, mean over
pictures).
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from canvit.gaze.config import GazeConfig
from canvit.gaze.data import GRID, GazeDataset, collate
from canvit.gaze.task import LN2, GazeRunTask, picture_mean
from canvit.scanpath.data import pixel_to_scene
from canvit.scanpath.models import _pixel_cells

LOGS = Path("/mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit/logs")
RETINA = "cmf0.75_res65_cps6"
GAIN = "gain over no policy [mean, 95 % interval]"
EXP42 = "jon_exp42_policy_seeds/exp42-p2l3-pg-e5.0-s{}-lr0.1x-from40960/checkpoints/step-57344.pt"
CKPT = {f"reconstruction-s{s}": LOGS / EXP42.format(s)
        for s in (1, 2, 3)}
CKPT |= {f"search-s{s}": LOGS / f"jon_exp43_search_policy_seeds/exp43-search-pg-e5.0-s{s}/checkpoints/step-5000.pt"
         for s in (1, 2, 3)}
CKPT["untrained"] = CKPT["reconstruction-s1"]  # the same model with a freshly initialised scorer


def _data():
    task = GazeRunTask(GazeConfig())
    for k, s in enumerate(task.sets):
        rng = np.random.default_rng(0)
        train = np.sort(rng.choice(s.indices("train"), 1000, replace=False))
        for part, idx in (("train", train), ("val", s.indices("val"))):
            yield task, k, part, GazeDataset(s, idx, set_id=k, scene_size=512, max_fixations=10, start="centre",
                                             glimpses="own")


def logits(name: str, out: str) -> None:
    from canvit.scanpath.canvit_models import CanViTModel, PolicyEpisode
    dev = torch.device("cuda")
    over = ("--cfg.retina", RETINA) if name.startswith("search") else ()
    ep = PolicyEpisode.load(CKPT[name], device=dev, need_policy=True, overrides=over)
    ep.amp = False  # fp32 on any GPU
    patcher = getattr(ep.model, "canvit", ep.model).patcher
    if patcher.fixed_retina is None:  # the search checkpoints are loaded on one retina already
        patcher.fix_retina(patcher.retina_names.index(RETINA))
    assert patcher.retina_names[patcher.fixed_retina] == RETINA
    if name == "untrained":
        torch.manual_seed(0)
        ep.joint = ep.task.build_policy(ep.model, device=dev, canvas_grid=GRID, generator=torch.Generator(device=dev))
        ep.joint.scorer.eval()
    model = CanViTModel(ep, "policy", cue_mixture=ep.is_search)
    res = {}
    for task, k, part, ds in _data():
        loader = torch.utils.data.DataLoader(ds, batch_size=32, num_workers=4, collate_fn=collate)
        rows = []
        for b in loader:
            b = {key: v.to(dev) for key, v in b.items()}
            n = b["fix"].shape[1] - 1
            with torch.no_grad():
                lg = model.forced_logits({**b, "cue": torch.full((len(b["fix"]),), -1, device=dev)}, n)
            for i in range(len(lg)):
                rows.append(lg[i, :int(b["n_fix"][i]) - 1].half().cpu())
        res[f"{task.sets[k].name}_{part}"] = torch.cat(rows)
    Path(out).mkdir(parents=True, exist_ok=True)
    torch.save(res, Path(out) / f"{name}.pt")


def _tables(ds, task, k):
    """Per predicted fixation, in the order of ``logits``: target cell, distance of every cell from the current
    fixation, picture size index, picture."""
    c = (torch.arange(GRID) + 0.5) * 2 / GRID - 1
    cells = torch.stack([c.repeat(GRID), c.repeat_interleave(GRID)], -1)
    cell, dist, size, pic, sizes, tab, t_ = [], [], [], [], {}, [], []
    for j in range(len(ds)):
        i = int(ds.indices[j])
        hw, px = ds.data.size(i), ds.data.xy(i, ds.max_fix)
        fix = pixel_to_scene(torch.tensor(px, dtype=torch.float32), hw=hw, scene=512)
        grid, count = _pixel_cells(*hw, 512, GRID)
        if hw not in sizes:
            sizes[hw] = len(sizes)
            with np.errstate(divide="ignore"):
                tab.append((np.log(count), task.bias[k].cell_log_prob(*hw, 512, GRID)))
        cell.append(torch.from_numpy(grid[px[1:, 1].astype(int), px[1:, 0].astype(int)]))
        dist.append(torch.cdist(fix[:-1], cells))
        n = len(px) - 1
        size += [sizes[hw]] * n
        pic += [int(ds.data.picture[i])] * n
        t_ += list(range(1, n + 1))
    logn, logb = (torch.tensor(np.stack([x[q] for x in tab]), dtype=torch.float32) for q in (0, 1))
    return {"cell": torch.cat(cell), "dist": torch.cat(dist), "size": torch.tensor(size), "pic": np.array(pic),
            "t": np.array(t_), "logn": logn, "logb": logb}


def _logp(d, score, w):
    n, b = d["logn"][d["size"]], d["logb"][d["size"]]
    on = n.isfinite()
    dens = torch.where(on, b - n, 0.0)  # log centre bias per pixel
    lp = torch.log_softmax(w[0] * score + w[1] * dens - w[2] * d["dist"] + n, -1)
    return lp.gather(1, d["cell"][:, None])[:, 0], b.gather(1, d["cell"][:, None])[:, 0]


def _fit(d, score, free):
    """Convex: maximum likelihood over the weights in ``free``."""
    w = torch.zeros(3, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn="strong_wolfe")
    mask = torch.tensor([float(i in free) for i in range(3)])

    def closure():
        opt.zero_grad()
        loss = -_logp(d, score, w * mask)[0].mean()
        loss.backward()
        return loss
    opt.step(closure)
    return (w * mask).detach()


def _paired_interval(a, b, pic, n=2000):
    """Mean over pictures of a - b and its 95 % bootstrap interval over pictures."""
    _, inv = np.unique(pic, return_inverse=True)
    d = np.bincount(inv, a - b) / np.bincount(inv)
    boot = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    return [round(float(x), 4) for x in (d.mean(), *np.quantile(boot, (0.025, 0.975)))]


def fit(out: str) -> None:
    out_ = Path(out)
    d = {f"{task.sets[k].name}_{part}": _tables(ds, task, k) for task, k, part, ds in _data()}
    names = sorted(p.stem for p in out_.glob("*.pt"))
    terms = {"temperature": (0,), "+ centre bias": (0, 1), "+ distance": (0, 1, 2)}
    res: dict = {}
    habits = {}  # centre bias + distance without any policy: what a policy has to beat
    for name in ["no policy", *names]:
        s = (torch.load(out_ / f"{name}.pt") if name in names
             else {k: torch.zeros(len(v["cell"]), GRID * GRID) for k, v in d.items()})
        for set_ in ("AVS", "WILMING"):
            tr, va = d[f"{set_}_train"], d[f"{set_}_val"]
            norm = lambda x: x.float() - x.float().mean(-1, keepdim=True)  # noqa: E731
            str_, sva = norm(s[f"{set_}_train"]), norm(s[f"{set_}_val"])
            scale = float(str_.std()) or 1.0
            for label, free in terms.items():
                if name == "no policy":
                    free = tuple(f for f in free if f)
                w = _fit(tr, str_ / scale, free)
                lp, lb = _logp(va, sva / scale, w)
                ig = ((lp - lb) / LN2).numpy()
                res.setdefault(set_, {}).setdefault(name, {})[label] = {
                    "ig": picture_mean(ig, va["pic"]), "weights_score_bias_distance": [round(float(x), 3) for x in w],
                    "ig_t2_9": picture_mean(ig[va["t"] > 1], va["pic"][va["t"] > 1])}
                if label == "+ distance":
                    habits.setdefault(set_, ig)
                    res[set_][name][GAIN] = _paired_interval(ig, habits[set_], va["pic"])
    (out_ / "table.json").write_text(json.dumps(res, indent=1))
    for set_, r in res.items():
        print(f"\n{set_} (validation, bits per fixation over the centre bias)")
        for name, row in r.items():
            print(f"  {name:20s}" + "".join(f"  {k}: {row[k]['ig']:+.3f}" for k in terms),
                  row[GAIN], row["+ distance"]["weights_score_bias_distance"])


if __name__ == "__main__":
    {"logits": logits, "fit": fit}[sys.argv[1]](*sys.argv[2:])

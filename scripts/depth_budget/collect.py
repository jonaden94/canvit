"""Measure many glimpse x depth schedules on CanViT checkpoints (GPU part of the study).

For every image of a fixed IN1k-val subset and every schedule (``schedules.py``) it records
the last glimpse's quality against the DINOv3 teacher: IN1k top-1 of the teacher's linear
probe on the predicted CLS, the probe's max softmax (confidence), the CLS cosine and the
scene (patch) cosine. All schedules of one model see the same images and the same glimpse
locations, so differences between schedules are paired.

Schedules share prefixes (8,8,16 and 8,8,4 both start with 8,8): the trie of prefixes is walked
depth-first, keeping only the states on the current path. Cost per image = ``trie_cost``.

    python scripts/depth_budget/collect.py --jobs jobs.txt --out DIR [--worker 0 --n-workers 2]

``jobs.txt``: one job per line, ``name|checkpoint|policy|families`` (families comma-separated,
policy ``c2f`` or ``random``). Each job writes ``DIR/raw/<name>__<policy>.npz``; finished jobs
are skipped, so a rerun resumes.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import schedules as S  # noqa: E402

warnings.filterwarnings("ignore")
log = logging.getLogger("depth_budget")


def build(ckpt: str, dev: torch.device, n_images: int, batch: int):
    from canvit.distill.config import Config
    from canvit.distill.task import DistillRunTask

    p = torch.load(ckpt, weights_only=False, map_location="cpu")
    cfg = Config(val_dir=Path(os.environ["VAL_DIR"]), batch_size_per_gpu=batch, num_workers=6,
                 n_val_samples=n_images)
    if os.environ.get("VAL_INDEX_DIR"):
        cfg.val_index_dir = Path(os.environ["VAL_INDEX_DIR"])
    task = DistillRunTask(cfg)
    model, _ = task.build_model(dev, prior_model_config=p["model_config"])
    model.load_state_dict(p["model_state"], strict=True)
    model.eval().requires_grad_(False)
    return task, model, cfg, int(p["step"])


def viewpoints(policy: str, B: int, dev: torch.device, seed: int, n: int):
    from canvit.harness.rollout.viewpoint import Viewpoint, make_eval_viewpoints
    torch.manual_seed(seed)
    if policy == "c2f":
        return make_eval_viewpoints(B, dev, n)
    assert policy == "random"  # the training distribution: full scene, then random boxes
    return [Viewpoint.full_scene(batch_size=B, device=dev)] + [
        Viewpoint.random(batch_size=B, device=dev, min_scale=0.05) for _ in range(n - 1)]


def run_job(name, ckpt, policy, families, out: Path, n_images, batch, dev, compile_):
    dest = out / "raw" / f"{name}__{policy}.npz"
    if dest.exists():
        log.info("skip %s (exists)", dest.name)
        return
    task, model, cfg, step = build(ckpt, dev, n_images, batch)
    bb = model.backbone
    rec = bb.recurrence
    variable = bool(rec.enabled and rec.depth_min)
    scheds = sorted({s for f in families for s in S.family(f)})
    if not variable:  # a fixed-depth model only runs its own depth
        scheds = [s for s in scheds if set(s) == {bb.n_blocks}]
    readout = set(scheds)
    nodes = sorted({s[:i] for s in scheds for i in range(1, len(s) + 1)})
    nmax = max(len(s) for s in scheds)
    log.info("%s step %d %s: %d schedules, %d trie nodes, %d blocks/image", name, step, policy,
             len(scheds), len(nodes), S.trie_cost(scheds))
    if compile_ and variable:  # as harness/run.py: the looped modules, one graph for every K
        for m in (*bb.blocks, *model.canvas_read, *model.canvas_write):
            m.compile()

    teacher = task._load_teacher(dev)
    from canvit.distill.probe import load_probe
    probe = load_probe(cfg.teacher_name, dev)
    G = cfg.canvas_patch_grid_size
    idx = {s: i for i, s in enumerate(scheds)}
    N = n_images
    res = {k: np.zeros((len(scheds), N), np.float16) for k in ("scene_cos", "cls_cos", "conf")}
    res["correct"] = np.zeros((len(scheds), N), bool)
    res["pred"] = np.zeros((len(scheds), N), np.int16)
    labels_all = np.zeros(N, np.int16)
    teacher_correct = np.zeros(N, bool)
    amp = torch.autocast("cuda", dtype=torch.bfloat16)
    o0, t0 = 0, time.time()
    for bi, b in enumerate(task.build_val_loader().batches()):
        im, lab = b[0].to(dev, non_blocking=True), b[-1]
        B = len(lab)
        with torch.inference_mode(), amp:
            tf = teacher.forward_norm_features(im)
            tp, tc = tf.patches.float(), tf.cls.float()
            teacher_correct[o0:o0 + B] = (probe(tc).argmax(-1).cpu() == lab).numpy()
            vps = viewpoints(policy, B, dev, 1000 + bi, nmax)
            stack = {(): model.init_state(batch_size=B, canvas_grid_size=G)}
            for node in nodes:  # sorted = depth-first: a node's parent was just visited
                for k in [k for k in stack if len(k) >= len(node) or node[:len(k)] != k]:
                    del stack[k]
                with bb.at_depth(node[-1]):
                    o = model(image=im, state=stack[node[:-1]], viewpoint=vps[len(node) - 1])
                stack[node] = o.state
                if node in readout:
                    i = idx[node]
                    cls = task.cls_norm.destandardize(o.cls_pred.float().unsqueeze(1)).squeeze(1)
                    scene = task.scene_norm.destandardize(o.scene_pred.float())
                    pr = probe(cls).float().softmax(-1)
                    conf, pred = pr.max(-1)
                    sl = slice(o0, o0 + B)
                    res["scene_cos"][i, sl] = F.cosine_similarity(scene, tp, dim=-1).mean(1).cpu().numpy()
                    res["cls_cos"][i, sl] = F.cosine_similarity(cls, tc, dim=-1).cpu().numpy()
                    res["conf"][i, sl] = conf.cpu().numpy()
                    res["pred"][i, sl] = pred.cpu().numpy()
                    res["correct"][i, sl] = (pred.cpu() == lab).numpy()
        labels_all[o0:o0 + B] = lab.numpy()
        o0 += B
        if bi % 10 == 0:
            el = time.time() - t0
            log.info("%s %s: %d/%d images, %.0f s, ETA %.0f min", name, policy, o0, N, el,
                     el / o0 * (N - o0) / 60)
    assert o0 == N, (o0, N)
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(name=name, ckpt=ckpt, step=step, policy=policy, families=families, n_images=N,
                schedules=[S.key(s) for s in scheds], seconds=time.time() - t0,
                gpu=torch.cuda.get_device_name(dev), variable=variable)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, labels=labels_all, teacher_correct=teacher_correct,
                        meta=json.dumps(meta), **res)
    tmp.rename(dest)
    log.info("wrote %s (%.0f s)", dest, time.time() - t0)
    del model, teacher
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-images", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for lg in ("canvit", "httpx", "huggingface_hub"):
        logging.getLogger(lg).setLevel(logging.WARNING)
    jobs = [ln.split("|") for ln in Path(a.jobs).read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]
    dev = torch.device("cuda")
    for j, (name, ckpt, policy, fams) in enumerate(jobs):
        if j % a.n_workers == a.worker:
            run_job(name.strip(), ckpt.strip(), policy.strip(), fams.strip().split(","), a.out,
                    a.n_images, a.batch, dev, not a.no_compile)


if __name__ == "__main__":
    main()

# Training a fixation policy on human scanpaths (`gaze`)

> Written by Claude (AI, Claude Opus 5.5), 2026-12-20.

The task replays a person's scanpath through CanViT and trains the policy to predict where that person looked next:
after the glimpses at fixations 0..t-1 the policy scores the cells of its 32x32 grid, and the loss is the cross-entropy
with the cell of fixation t. There is no reinforcement learning. Code: `canvit/gaze/`. It needs the `scanpath` extra
(pysaliency).

```bash
python -m canvit.harness.run gaze --cfg.model-repo <pretrained .pt> --cfg.run-group <g> --cfg.run-name <n>
python -m canvit.harness.evaluate gaze --opts.ckpt <run>/checkpoints/best.pt --cfg.eval-split test --cfg.save-scores <file>.npz
```

On the cluster: `slurm/runs/exp53_human_gaze/exp53.sh`.

## Data

`python -m canvit.gaze.pool <_pysaliency folder> <out>` builds the pool (`GazeConfig.pool`): AVS and Wilming (train / val /
test by picture) and OSIE (test only). Its docstring lists what is left out and why. Every scanpath is one sample; fixation 0
is input only, fixations 1-9 are predicted. No human search gaze, and no COCO-Search18 picture, is in it.

## What the policy sees

| flag | values |
|---|---|
| `--cfg.features` | `canvas` (after the glimpses), `dinov3` (patch features of the whole sharp picture) |
| `--cfg.glimpses` | `own` (the person's fixations), `other_picture` (later glimpses where someone looked on another picture), `start` (only the first glimpse), `none` (blank canvas) |
| `--cfg.history` | past fixations as maps: distance, dx, dy of the last 4, all past positions, their number |
| `--cfg.start` | glimpse 0 at the person's `fixation` 0, or at the picture `centre` |

The scores are the scorer's output plus a learned weight times the log centre bias of the sample's set (a smoothed map of the
set's training fixations). `--cfg.init-policy <.pt>` starts the scorer's inner layers from another run's policy; the output
layer, the history input and the centre bias's weight start as in a fresh head of the same seed
(`--cfg.init-policy-scale`: a fixed factor that brings the loaded features to the size of fresh ones). `--cfg.backbone-lr` > 0 tunes the backbone too.

## Numbers

`ig_<set>`: information gain over the centre bias in bits per fixation, mean over pictures (near-duplicates and mirrored versions
count as one picture), also per fixation index (`_t1` ...). `ig` is the mean over the sets and picks `best.pt`. It is computed on
the grid; `canvit.scanpath` gives the same number on pixels up to the centre bias's change within a cell.

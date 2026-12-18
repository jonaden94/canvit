# Glimpse × depth budget study

How should a fixed compute budget be split between the number of glimpses and the depth
K of each glimpse, and where should the depth go? Measured on the exp49 variable-depth
checkpoints (`slurm/runs/exp49_variable_depth/`), which run at any K in [4, 16] per glimpse.

* `schedules.py` - the schedules: uniform (K 4..16 × 1..10 glimpses), every 2/3/4-glimpse
  schedule over K ∈ {4, 8, 12, 16}, and shaped profiles (flat / up / down / ends / middle /
  first / last) for 3-8 glimpses at 32 / 48 / 64 blocks.
* `collect.py` - GPU. One pass per model over a fixed IN1k-val subset; schedules that share a
  prefix share its forward passes. Writes `<out>/raw/<model>@<step>__<policy>.npz` with
  per-image top-1 (teacher's linear probe on the predicted CLS), confidence, CLS and scene
  cosine to the DINOv3 teacher.
* `report.py` - CPU. Figures, CSV tables and `report.md` under `<out>/report/`.

Run (interactive allocation, MIG slices are fine for this):

```bash
salloc --no-shell -p grete:interactive --gpus=2g.20gb:2 --cpus-per-task=24 --mem=110G -t 08:00:00
# jobs.txt: name@step|checkpoint|c2f or random|families   (see collect.py)
srun --jobid=<id> --overlap -n1 -c 24 --gpus=2 run_workers.sh   # one worker per slice
.venv-cu126/bin/python scripts/depth_budget/report.py --out <out>
```

Gotchas found on the way: give the `srun` step `-c` and `--gpus` explicitly (two steps with
`--gpus=1 --overlap` landed on the SAME MIG slice with one CPU between them), and the login
shell's `OMP_NUM_THREADS=1` is inherited (`nproc` then says 1 although 24 CPUs are there).
Cost: 6083 blocks per image per model for all families, ~0.6 s per image on a 2g.20gb slice.

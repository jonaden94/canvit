# Recurrent backbone (bViT / reViT) — design note, 2026-11-19

Jonathan asked (2026-11-15) for the two single-block-recurrence papers to be implemented
and tested on ImageNet, standalone; that is `~/caglar/repos/recurrent-vit` (package `rvit`,
not part of this repo). This note records how the same two methods were then put into the
CanViT backbone as an **opt-in** switch.

* bViT — Byra et al., arXiv:2605.10661. One block looped L times.
* reViT — Bulat et al., arXiv:2610.12448. Shared block, FFN = bank of E experts whose
  WEIGHTS are merged per step by a router that sees only the depth `s_t = t/(L-1)`;
  three parameter-only aux losses (balance, z, diversity).

## Switch and fields

`CanViTConfig.recurrence: RecurrenceConfig` (`canvit/core/backbone/recurrence.py`).
`enabled=False` (default) = the old backbone: same modules, same state_dict keys, same
numbers (`test_recurrence.py::test_off_is_the_old_model`, and every digest test unchanged).

| field | meaning |
|---|---|
| `enabled` | master switch |
| `depth` | computational depth L; `None` = registry depth (12 for vits16/vitb16) |
| `n_templates` | parameter depth; step t runs `blocks[t % n_templates]` (1 = full sharing) |
| `n_experts` | 1 = bViT; >1 = reViT (paper default 4) |
| `router_hidden` | reViT router width (16) |
| `step_embed` | bViT-TE per-step embedding |
| `lambda_bal/z/div` | reViT aux-loss weights (1e-2 / 1e-3 / 1e-3, as in rvit) |
| `depth_min`, `depth_sampler` | variable depth: K per optimizer step in `[depth_min, depth]`; 0 = off |
| `time_cond` (`time_hidden`, `time_freq_dim`) | DéjàView time gates |
| `share_canvas_attn` | loop the canvas read/write modules too |

## Decisions

* **`backbone.n_blocks` stays the COMPUTATIONAL depth.** So `compute_rw_positions`, the
  per-block `TokenModulation` and the forward loop needed no change in meaning;
  `backbone.blocks` holds only the templates, `backbone.run_block(t, ...)` picks one.
* **Only the ViT trunk recurs.** Canvas read/write cross-attention keeps one module per
  position, as before. Sharing those too would be a separate experiment.
* **Config lives in `CanViTConfig`, not in the backbone name.** It is then serialized in
  every checkpoint's `model_config` and rebuilt by all loaders (`coerce_nested_configs`,
  dacite); `in1k`'s probe lookup by `backbone_name` keeps working. Every `create_backbone`
  call that feeds a `CanViT` passes `recurrence=cfg.recurrence`; `CanViT.__init__` asserts
  the two agree, so a missed call site fails loudly instead of building the wrong model.
* **Aux losses are added in `harness/loop.py`,** once per optimizer step after the rollout
  backward and before the DDP AllReduce (they are parameter-only and identical on every
  rank). Only when the backbone has a router and it trains. The loop emits
  `recurrence/aux_{bal,z,div}`, `recurrence/gate_max` and `recurrence/w_cos_max`; the
  tracker prefixes them, so in wandb they are **`train/recurrence/*`**.
* **DINOv3 init refuses a recurrent backbone** (`dinov3_init.py`): there is no canonical
  layer for a shared block, and an expert bank has no `mlp.fc1` keys, which the loader's
  key-dropping would have skipped SILENTLY.
* Kept CanViT's block (LayerNorm + LayerScale 1e-5, qkv without K bias, RoPE). rvit's bViT
  used RMSNorm and no LayerScale; that is a norm choice, not the recurrence.
* Weight decay: CanViT's optimizer applies one decay per module group to all params
  (biases included). rvit excluded `b1/b2`; noted because rvit's reViT-S collapse
  (2026-11-18) involved the undecayed biases growing under L_div.

## Use

```bash
# distill from scratch, bViT-B
EXTRA_ARGS="--cfg.model.recurrence.enabled"
# reViT-B, 4 experts
EXTRA_ARGS="--cfg.model.recurrence.enabled --cfg.model.recurrence.n-experts 4"
```

Not with `--cfg.init-backbone-from-teacher`, and not seeded from a non-recurrent
checkpoint (strict load fails on the key mismatch, by design). Downstream `ade20k`/`in1k`
inherit the setting from the pretrained checkpoint's `model_config`.

## exp48 results, seed 0, 2026-11-25

Launcher `slurm/runs/exp48_recurrence/exp48.sh`, pin `3e42f3b`. The ViT baseline is
jon_exp32_pretrain_lrdrop/exp32-uniform16, which has the same config, the same data order
(schedule seed 0, 3211 shards) and the same 256-image val subset, on an older code pin.
Its val history comes from its local wandb files
(`/mnt/vast-nhr/projects/nib00021/jonathan/wandb/run-*-q5m790pl/*.wandb`, read-only:
copy them before opening with `wandb.sdk.internal.datastore`, which opens r+b). Its wandb
run is not reachable through the API.

Val at step 196,608 (the last step validated on all three; ours validate at each job
START, so 204,800 comes with the next job):

| | scene_cos_raw | cls_cos_raw | in1k top1 t0 | in1k top1 t9 | trunk params |
|---|---:|---:|---:|---:|---:|
| ViT (12 blocks) | 0.877 | 0.725 | 59.0 | 65.2 | 85.1 M |
| bViT (1 block) | 0.828 | 0.558 | 37.5 | 41.8 | 7.1 M |
| reViT (1 block, E=4) | 0.836 | 0.590 | 39.5 | 46.1 | 21.3 M |

* The gap opens after ~16k steps and widens monotonically on every metric, e.g.
  scene_cos ViT − bViT: 0.020 at 32k, 0.029 at 65k, 0.040 at 98k, 0.049 at 197k.
* reViT ≥ bViT on the cos metrics from ~100k on (+0.008 scene, +0.032 cls at 197k).
* top-1 is on 256 images (SE ≈ 3 points at 45 %), so bViT vs reViT top-1 is within noise.
  The cos metrics are the reliable ones.
* reViT did not collapse: train/recurrence/w_cos_max 0.40 (25k) → 0.16 (204k).
  CORRECTED 2026-12-01: an earlier version read gate_max 0.98 as "each depth picks ~one
  expert". gate_max is the single max over ALL steps. The gates read from the checkpoints
  are near one-hot only at the last steps and soft mixtures in between (s0 per-step max at
  204,800: .79 .69 .55 .40 .30 .33 .34 .53 .73 .88 .95 .98; mean normalized entropy 0.66,
  s1 0.72, s2 0.71).
* 204,800 steps × batch 64 = 13.1 M samples ≈ 1 pass over IN21k (13.15 M). Only ~105k
  steps at peak lr (warmup 100k, then constant). exp32 continues to 1.43 M.

## exp48, 3 seeds, 2026-12-01

Val at 196,608, mean ± sd over seeds 0/1/2 (ViT: exp32-uniform16, one seed):

| | scene_cos_raw | cls_cos_raw | top1 t0 | top1 t9 |
|---|---:|---:|---:|---:|
| ViT | 0.877 | 0.725 | 59.0 | 65.2 |
| bViT | 0.829 ± 0.001 | 0.559 ± 0.004 | 37.0 ± 0.6 | 41.5 ± 2.0 |
| reViT E=4 | 0.837 ± 0.000 | 0.587 ± 0.003 | 39.7 ± 1.2 | 44.5 ± 1.4 |

Seed 0 at 401,408: scene_cos ViT 0.896 / bViT 0.843 / reViT 0.856; cls_cos 0.784 / 0.609 /
0.651; top1 t9 73.4 / 48.0 / 50.8. ViT at 1,425,408 (its last val): 0.919, 0.853, 76.6.
All seeds share the same 256 val images, so the sd does not include val-sample noise.

Submitted 2026-12-01 to 1,433,600 = exp32-uniform16's last checkpoint (last val on both
sides is 1,425,408; exp32 never ran its LR-drop phase): bvit s0/1/2 = 17713011/2/3, revit
s0/1/2 = 17713014/5/6. The IN21k workspace u25995-inet21k-feat2 expires 2026-12-21 with no
extensions left.

Outcome: NONE of the six runs reached 1,433,600. From 2026-12-11 13:52 on every task died in
~20 s with `srun: fatal: NodeAddr count must equal that of NodeName records` (a SLURM
configuration fault on the cluster, not our code), which used up the rest of the arrays. Last
checkpoints: bvit 1,179,648 / 991,232 / 983,040, revit 1,122,304 / 892,928 / 827,392. All are
end-of-job checkpoints, so resubmitting exp48.sh continues them.

## exp48, longer runs, 2026-12-12

Last step validated on every run of both arms, 819,200 (mean ± sd, 3 seeds; ViT one seed):

| | scene_cos_raw | cls_cos_raw | top1 t0 | top1 t9 |
|---|---:|---:|---:|---:|
| ViT | 0.912 | 0.831 | 73.8 | 75.4 |
| bViT | 0.857 ± 0.000 | 0.654 ± 0.003 | 48.8 ± 0.7 | 54.3 ± 3.4 |
| reViT E=4 | 0.878 ± 0.001 | 0.722 ± 0.005 | 58.1 ± 1.5 | 66.4 ± 0.4 |

* bViT seed 0 at 1,171,456: scene 0.862, cls 0.667, top1 t9 59.4 (ViT there: 0.915, 0.842,
  78.5). ViT passed bViT's scene and cls values at step 147,456.
* The scene gap stopped widening: ViT − bViT 0.048 (197k), 0.052 (401k), 0.054 (819k),
  0.053 (1.17M, seed 0).
* Whole model 95.2 M (ViT) vs 17.2 M (bViT); bViT's canvas read/write modules (9.5 M) are
  larger than its trunk (7.1 M). Compute per glimpse is the same.

## Variable depth (DéjàView), 2026-12-12

Burzio et al., arXiv:2605.30215: the bViT block, but K is drawn per training step, so one
checkpoint serves a range of K. Launcher `slurm/runs/exp49_variable_depth/exp49.sh`.

**Evidence that it transfers to recognition** (recurrent-vit, bViT-B, IN1k, 300 epochs, seed 0,
val top-1 of the final weights; one seed, so differences below ~0.5 are not established):

| model \ K at test | 4 | 8 | 12 | 16 | 24 |
|---|---:|---:|---:|---:|---:|
| trained at that K only | 70.5 | 76.3 | 78.1 | 77.6 | 78.0 |
| the K=12 model at other K | 0.2 | 38.8 | 78.1 | 41.5 | 7.4 |
| K in [4,16], no gates | 37.5 | 75.5 | 76.9 | 76.6 | 75.6 |
| K in [4,16], time gates | 52.8 | 77.3 | 78.5 | 78.5 | 50.2 |

**What was ported, and where it had to differ from the paper**

* K is drawn once per OPTIMIZER STEP (`sample_depth`, from `(seed, step)`), and holds for the
  whole rollout: every glimpse, every branch, every rank. The paper has one forward per step,
  so it has no such choice. K per glimpse: `depth_per_glimpse`, see the last section.
* Loss only on the result of the last block, as in the paper: no change, CanViT's losses
  already read the canvas and CLS after the full glimpse.
* Time gates act on the trunk block only (attention branch, MLP branch, output), zero-init.
  The canvas read/write modules are not gated. Not in the paper because it has no canvas.
* Canvas schedule: recomputed for K by `compute_rw_positions` (1 read + 1 write at K=4,
  4 + 4 at K=16). By default module i serves the i-th read/write, so later modules train only
  on the larger K. Kept unshared so that at K=12 the model is exp48's bViT plus gates.
  `share_canvas_attn` loops them, at 3.2 M instead of 12.6 M parameters; it is also the only
  way to run K > `depth`.
* Range [4, 16] instead of the paper's [8, 16]: mean K = 12 = exp48's fixed depth, so average
  trunk compute matches, and it is the range tested in recurrent-vit.
* `torch.compile`: variable-depth runs compile the block and the canvas modules, not the whole
  forward. That would make one graph per K, and torch stops compiling after 8.
* A frozen trunk (probe, policy_only) always runs at `depth`. To use another K:
  `with model.backbone.at_depth(K): ...`. Distill validation reports K = 4, 8, 12 as
  `val/{scene_cos_raw,cls_cos_raw,in1k_tts_top1}_K{04,08,12}` on the same glimpses as K = 16.
  ade20k / in1k evaluation has no depth option yet.

**Checked 2026-12-12** (V100, real distill data, batch 64, 2 x 64 steps incl. a resume): K
changes every step and resumes with the same sequence, step time scales with K, no recompile
on a new K, peak 17.7 GB at K = 16. With depth fixed nothing moved: the eight task digests give
the same hashes before and after the change (they differ from the recorded ones on that node's
CPU, before the change as well), and the rollout parity digest passes. Not yet run on an A100.

* Compile cost, vitb16, 2 glimpses, batch 32, V100 fp16: whole forward 158 ms per step but
  ~125 s of compiling per K; block-wise 174 ms and ~20 s once; eager 316 ms.
* Do not judge speed on a V100: validation runs in bf16, which that GPU cannot compile, and
  torch then leaves the block-wise modules eager for training too (2x slower).
* Found on the way, NOT fixed because it is shared trainer code: `DistillRunTask.evaluate`
  enters the same `torch.autocast` object twice (`with amp:` around `validate`, and again in
  `compute_raw_targets`), so autocast stays ON (bf16) after the first validation for the rest
  of the job. In a minimal bf16 test it changed no gradient; on a GPU without bf16 the first
  training step with viz crashes on a dtype mismatch. Fix: give the inner one its own object.

## Loss after every canvas write (`--cfg.step-loss-gamma`), 2026-12-12

Caglar's idea, exp49 `ARM=vk-tc-sl` (pin 2b6d523): DéjàView supervises only z_K, to save decoder
passes; RAFT supervises every iteration. Here the scene and CLS heads also read the model after
each earlier canvas write, same targets.

* At the writes, not after every block: the canvas does not change in between.
* Weighted MEAN with weight 0.8^(writes still to come). At K = 16 the weights are .17 .22 .27
  .34, at K = 4 it is the plain loss. A sum would make large-K batches ~3x larger.
* Not implied by variable K: with time gates, block 4 of a 16-step pass is told t = 4/16, so
  it is not the end of a 4-step pass. Without gates they are identical (tested).
* Risk: early writes are pulled towards finished predictions, which may cost quality at K = 16.
  Decide on `scene_cos_raw` / `cls_cos_raw` and `_K04/_K08/_K12` against `vk-tc` at equal steps.
* `_exitNN` is logged only by this arm's pin. For `vk-tc`, evaluate its checkpoints with this code.
* Cost: +17 % per step at K = 12 (V100, compiled, batch 32), 21 GB peak at batch 64.

## A depth for every glimpse (`depth_per_glimpse`), 2026-12-14

Goal (caglar): how to spend a compute budget over glimpses and depth, e.g. 8,8,16,16 vs
12 x 4 vs 16 x 4 vs 8 x 5. `vk-tc` and `vk-tc-sl` draw one K per rollout, so they never train on
a mixed schedule. exp49 is now a 2 x 2 (seed 0, from scratch, pin caaa952 for the new arms):

| | loss after the last block | loss after every canvas write |
|---|---|---|
| one K per rollout | `vk-tc` | `vk-tc-sl` |
| one K per glimpse | `vk-tc-pg` | `vk-tc-pg-sl` |

Fixed-depth control: exp48 bViT, K = 12, without time gates. There is no fixed K = 16 run.

Pilot on the per-rollout models, 2048 IN1k val images, coarse-to-fine glimpses, cls_cos of the
last glimpse (schedules are paired on the same images and glimpses; one seed, unfinished runs):

| schedule | blocks | vk-tc 188k | vk-tc-sl 188k | vk-tc 279k | top-1 279k |
|---|---:|---:|---:|---:|---:|
| 12 x 4 | 48 | .571 | .564 | .616 | 52.2 |
| 16,8,8,16 | 48 | .572 | .567 | .618 | 51.5 |
| 16 x 3 | 48 | .568 | .561 | .614 | 51.6 |
| 8,8,16,16 | 48 | .564 | .564 | .610 | 51.6 |
| 16,16,8,8 | 48 | .550 | .558 | .594 | 48.9 |
| 8 x 6 | 48 | .546 | .558 | .591 | 47.6 |
| 8 x 5 | 40 | .548 | .559 | .591 | 48.5 |
| 12 x 5 | 60 | .577 | .570 | .623 | 52.7 |
| 16 x 4 | 64 | .578 | .568 | .623 | 52.5 |

* Cost is close to proportional to the total number of blocks (V100, batch 32: ~3 ms + 3 ms per
  block), so compare at equal totals.
* With coarse-to-fine, glimpse 5 is the last quadrant: 4 vs 5 glimpses also differs in coverage.
* Validation logs uniform schedules only. Run mixed ones on the saved checkpoints with
  `with model.backbone.at_depth(K):` around each glimpse.

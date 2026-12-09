#!/bin/bash
# exp48 (row 7, 2026-12-04; Jonathan's OK 2026-12-04): the first prompt-cued search runs on the curated
# release basic-v4. Base model: exp38 LR decay step-442368. Prompt-cued, TEXT ONLY (visual share 0, Jonathan
# 2026-12-04: visual prompts later; the trials are the same as at share 0.5, only the prompt type differs), one retina (cmf0.75_res65_cps6), FiLM U-Net head and PG policy as exp43 (64 / 3 / 3, fractional
# per-glimpse reward, entropy target 4.0, LR 4e-4 constant), supervise every, batch 32, 20,000 steps; truncated
# BPTT in chunks of 2 glimpses in both arms; the full val set (text) every 4000 steps, best.pt on it.
# Arms (record: canvit_claude/canvit/search/release_v4/plan.md, every resolved setting per arm):
#   ft      the whole model trains: backbone at 1e-5 (decision 6: a lower backbone LR), AdaLN + one prompt token
#           (1x1: a text prompt is one token; with every slot full no attention mask is built, so the masked-SDPA
#           NaN of plan.md D1 cannot occur)
#   ft2a    (D5 option (2a), Jonathan 2026-12-07) ft with the prompt modules in the backbone's optimizer group (LR 1e-5,
#           --cfg.prompt.optim-group backbone); block 0's attention on the math kernel (automatic since 5f4a283). exp48-ft
#           (s1, stopped at 4000) had them at the heads' 4e-4: no learning, then flash's block-0 backward exploded
#   vmix / vonly  (row 7 visual prompts, Jonathan's go 2026-12-07) = ft2a + visual share 0.5 / 1.0 (overrides the
#           share 0 above; tyro takes the last flag), prompt tokens 2x2 (text = one token + 3 masked slots; empty
#           visual cells masked). vmix validates text and visual (two passes), vonly visual only. Smokes 17838674-6:
#           0.79 s/step, 18.6 GB (canvit_claude/canvit/search/release_v4/plan.md section 9)
#   v5-vmix / v5-vonly  (row 7, Jonathan 2026-12-07) = vmix / vonly on basic-v5 (basic-v4 without picture cues from val
#           pictures or their near-duplicates; vmix / vonly on v4 were cancelled for that). Run names exp48-v5-<arm>-s<seed>
#   v5-vmix-40k / v5-vmix-distill-40k  (row 22, Jonathan via canvit_manager 2026-12-09 19:5x: the no-map half of the
#           2x2 grid map x distillation, next to exp51's 40k centred arms) = v5-vmix 1:1, 40,000 steps (default for these
#           arms); distill-40k adds C1's distillation: --cfg.prompt.distill-weight 1.0 with the scene head in the
#           backbone group (--cfg.prompt.scene-optim-group backbone, as in every exp51 arm; without it the scene head
#           would train at the heads' 4e-4; set in both arms so they differ only in the distill weight: without
#           distillation no scene head is built and the flag has no effect). Human eval at every val as exp51.sh
#           (final-run rule: config = exp51e-centred except map / distill fields). No cosine map, so no centring. Evals = current main's defaults
#           (CS18 split1 valid at every val, average picture cue). Record canvit_claude/canvit/search/zeroshot_improve/no_map_40k.md
#   frozen  the backbone is frozen; the prompt enters through the FiLM heads and the policy only (no AdaLN, no
#           tokens: the frozen backbone records no graph, so they would get no gradient); chunked BPTT 2 frees the
#           head and policy graphs every 2 glimpses (SearchRunTask.bptt_for)
# A100 timing (smoke 2026-12-05, 40 GB cards, batch 32): ft 0.81 s/step (peak 19 GB), frozen 0.54 s/step (10 GB); per
# array task ~10-20 min start-up (model build, val loader, epoch build) + a ~3 min final val (9 min when cold). So:
#   ft:     STEPS_PER_JOB=4000 TIME=01:50:00 (5 tasks + 1 spare)   frozen: STEPS_PER_JOB=8000 TIME=01:50:00 (3 + 1)
# Submit: ARM=ft|ft2a|frozen SEED=1 TRAIN_COMMIT=<sha> STEPS_PER_JOB=... TIME=... [QOS=2h] bash slurm/runs/exp48_search_v4/exp48.sh
# Dry run (no submit): DRY=<out.json> ARM=... SEED=... bash ... -> the resolved config (dump_config.py)
# PRINT_ARGS=1 ARM=... SEED=... bash ... -> print EXTRA_ARGS and exit (the smoke runs these, plus its overrides)
set -euo pipefail

ARM="${ARM:?ARM=ft|ft2a|vmix|vonly|v5-vmix|v5-vonly|v5-vmix-40k|v5-vmix-distill-40k|frozen}"
SEED="${SEED:?SEED}"
RUN_GROUP=jon_exp48_search_v4
RUN_NAME=exp48-$ARM-s$SEED
LR=0.0004                     # heads (incl. the prompt modules) and policy, as exp43
case $ARM in *-40k) MAX_STEPS="${MAX_STEPS:-40000}" ;; esac
MAX_STEPS="${MAX_STEPS:-20000}"
STEPS_PER_JOB="${STEPS_PER_JOB:?STEPS_PER_JOB (from the A100 timing)}"
N_JOBS=$(( (MAX_STEPS + STEPS_PER_JOB - 1) / STEPS_PER_JOB ))
ARRAY="${ARRAY:-0-${N_JOBS}%1}"          # one spare task: resumes after a time limit, else exits at once
TIME="${TIME:?TIME (from the A100 timing)}"
MEM="${MEM:-64G}"
NGPU=1
TASK=search
CKPT=/mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit/logs/jon_exp38_multi_retina/exp38-multi-retina-4gpu-lr2x-s1-decay0.1x-from360k/checkpoints/step-442368.pt
case $ARM in
  v5-*) RELEASE=/mnt/vast-nhr/projects/nib00021/jonathan/datasets/visual_search/search_release/basic-v5 ;;
  *)    RELEASE=/mnt/vast-nhr/projects/nib00021/jonathan/datasets/visual_search/search_release/basic-v4 ;;
esac
[ -f "$CKPT" ] || { echo "REFUSING: $CKPT missing"; exit 1; }
[ -f "$RELEASE/meta.json" ] || { echo "REFUSING: $RELEASE missing"; exit 1; }

COMMON="--cfg.dataset release --cfg.release-dir $RELEASE --cfg.prompt.cue prompt --cfg.prompt.visual-share 0
 --cfg.model-repo $CKPT --cfg.retina cmf0.75_res65_cps6 --cfg.seed $SEED
 --cfg.batch-size 32 --cfg.eval-batch-size 32 --cfg.num-workers 12
 --cfg.max-steps $MAX_STEPS --cfg.val-every 4000 --cfg.viz-every 2000 --cfg.log-every 20
 --cfg.peak-lr $LR --cfg.weight-decay 0.0001 --cfg.warmup-steps 0 --cfg.lr-schedule constant --cfg.supervise every
 --cfg.head-block-layers 3 --cfg.head-levels 3 --cfg.wandb-project $RUN_GROUP
 --rl.block-layers 3 --rl.policy-levels 3 --rl.reward fractional --rl.reward-center running_mean
 --rl.reward-scale running_std --rl.policy-lr $LR --rl.policy-weight-decay 0.0001 --rl.policy-betas 0.9 0.999
 --rl.policy-warmup-steps 0 --rl.policy-warmup-frac 0
 --rl.objective pg --rl.entropy-target 4.0 --rl.entropy-alpha-min 1e-6 --rl.entropy-alpha-max None
 --rl.entropy-alpha-init None --rl.entropy-update per_rollout --rl.alpha-lr 0.01
 --opts.n-steps $STEPS_PER_JOB --opts.resume True --opts.amp-dtype bfloat16"
case $ARM in
  ft)     ARM_ARGS="--cfg.prompt.tokens 1x1 --cfg.prompt.backbone-lr 1e-5" ;;
  ft2a)   ARM_ARGS="--cfg.prompt.tokens 1x1 --cfg.prompt.backbone-lr 1e-5 --cfg.prompt.optim-group backbone" ;;
  vmix|v5-vmix)   ARM_ARGS="--cfg.prompt.tokens 2x2 --cfg.prompt.backbone-lr 1e-5 --cfg.prompt.optim-group backbone --cfg.prompt.visual-share 0.5" ;;
  v5-vmix-40k) ARM_ARGS="--cfg.prompt.tokens 2x2 --cfg.prompt.backbone-lr 1e-5 --cfg.prompt.optim-group backbone --cfg.prompt.visual-share 0.5 --cfg.prompt.scene-optim-group backbone" ;;
  v5-vmix-distill-40k) ARM_ARGS="--cfg.prompt.tokens 2x2 --cfg.prompt.backbone-lr 1e-5 --cfg.prompt.optim-group backbone --cfg.prompt.visual-share 0.5 --cfg.prompt.distill-weight 1.0 --cfg.prompt.scene-optim-group backbone" ;;
  vonly|v5-vonly) ARM_ARGS="--cfg.prompt.tokens 2x2 --cfg.prompt.backbone-lr 1e-5 --cfg.prompt.optim-group backbone --cfg.prompt.visual-share 1.0" ;;
  frozen) ARM_ARGS="--spec.train-backbone False --spec.task-grad-to-backbone False --cfg.prompt.no-adaln --cfg.prompt.tokens none" ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
# row 22 arms: c2's human eval at the val steps, exactly as exp51.sh's HUMANLIKE_ARGS (final runs: no hidden differences)
case $ARM in *-40k) ARM_ARGS="$ARM_ARGS --opts.human-eval-every 4000 --opts.human-eval-data /mnt/vast-nhr/projects/nib00021/jonathan/datasets/human_scanpaths/online_eval/cs18_fitscore_tp_100x5_s0.pt" ;; esac
EXTRA_ARGS="$(echo $COMMON) $ARM_ARGS"
[ -n "${PRINT_ARGS:-}" ] && { echo "$EXTRA_ARGS"; exit 0; }

cd /mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit
if [ -n "${DRY:-}" ]; then
  source .envrc.grete
  # the identity flags harness_train.sbatch adds in front (tyro takes the last occurrence of a flag)
  .venv-cu126/bin/python /mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit_claude/canvit/search/release_v4/dump_config.py \
    "$DRY" $TASK --cfg.run-group $RUN_GROUP --cfg.run-name $RUN_NAME --cfg.logs-dir "$LOGS_DIR" \
    ${WANDB_ENTITY:+--cfg.wandb-entity $WANDB_ENTITY} ${WANDB_DIR:+--cfg.wandb-dir $WANDB_DIR} $EXTRA_ARGS
  exit 0
fi
TRAIN_COMMIT="${TRAIN_COMMIT:?TRAIN_COMMIT=<commit with the basic-v4 sampler port>}"
mkdir -p "logs/$RUN_GROUP/$RUN_NAME/log"
export TASK RUN_GROUP RUN_NAME NGPU EXTRA_ARGS TRAIN_COMMIT HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
sbatch \
    --gpus-per-node=A100:$NGPU \
    --ntasks-per-node=$NGPU \
    ${QOS:+--qos=$QOS} \
    --mem=$MEM \
    --time=$TIME \
    --array="$ARRAY" \
    --output="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" \
    --error="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" \
    --export=ALL \
    slurm/harness_train.sbatch

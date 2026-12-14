#!/bin/bash
# exp49 — variable-depth bViT in the CanViT backbone (DéjàView, Burzio et al. 2605.30215),
# distill from scratch. ONE shared block; every optimizer step draws its own number of block
# evaluations K ~ Beta(2,1) in [4, 16], so one checkpoint runs at any K of that range.
#
#   ARM=vk-tc      variable K + time gates (the paper's full method)         <- main arm
#   ARM=vk-tc-sl   vk-tc + the loss after every canvas write, not only the last (gamma 0.8)
#   ARM=vk-tc-pg     vk-tc    + a new K for every GLIMPSE (mixed schedules such as 8,8,16,16)
#   ARM=vk-tc-pg-sl  vk-tc-sl + a new K for every glimpse
#   ARM=vk         variable K, no time gates                                 (ablation)
#   ARM=vk-tc-srw  vk-tc + ONE looped canvas read / write module             (ablation)
#
# Everything else equals exp48's ARM=bvit (= exp32-uniform16's recipe), which is the fixed
# K=12 control: 3 seeds in logs/caglar_exp48_recurrence. Mean K is 12, so the trunk costs the
# same per step on average. Compare at matched steps:
#   exp48 bvit  val/scene_cos_raw, val/cls_cos_raw      (its only depth, 12)
#   exp49       val/scene_cos_raw_K12, val/cls_cos_raw_K12, and _K04 / _K08;
#               the unsuffixed keys are K=16.
#   vk-tc-sl    also val/*_exit04 / _exit08 / _exit12 (a K=16 pass read early). Its
#               train/total_loss is a mix over the writes: compare the two sub-losses instead.
#
# DEFAULT = SMOKE: one 2 h job (8192 steps): speed, memory at K=16, NaNs, the K sweep. It
# does not say which arm is better (warmup is 100k steps). ARRAY=0-24%1 = 204,800 steps, the
# length at which exp48 has 3 seeds; a later submit RESUMES the run.
#
# Usage:
#   ARM=vk-tc bash slurm/runs/exp49_variable_depth/exp49.sh
#   ARM=vk-tc SEED=1 ARRAY=0-24%1 bash slurm/runs/exp49_variable_depth/exp49.sh
#
# NOTHING IS SUBMITTED by writing this file.
set -euo pipefail

ARM=${ARM:?set ARM=vk-tc|vk-tc-sl|vk-tc-pg|vk-tc-pg-sl|vk|vk-tc-srw}
TRAIN_COMMIT=7d9c6a9   # variable depth + time gates; an arm below may override it
SEED=${SEED:-0}

# === ESSENTIALS ===
RUN_GROUP=caglar_exp49_variable_depth
RUN_NAME=exp49-uniform16-${ARM}-s${SEED}
ARRAY=${ARRAY:-0-0%1}        # smoke: 1 job x 8192 steps
TIME=0-02:00:00
MEM=128G
NGPU=1
TASK=distill

# === config (= exp32-uniform16, plus an explicit seed) ===
CFG_WANDB_PROJECT=caglar_exp49_variable_depth
CFG_SEED=$SEED
CFG_PEAK_LR=0.0004
CFG_BATCH_SIZE_PER_GPU=64
CFG_STEPS_PER_JOB=8192
# 8192 = exp32's and exp48's cadence, so every val point lands on a step they validated.
CFG_VAL_EVERY=${VAL_EVERY:-8192}
CFG_LOG_EVERY=512
CFG_NUM_WORKERS=4
REC_ARGS="--cfg.model.recurrence.enabled --cfg.model.recurrence.depth 16 --cfg.model.recurrence.depth-min 4"
case "$ARM" in
    vk-tc)     REC_ARGS="$REC_ARGS --cfg.model.recurrence.time-cond" ;;
    vk-tc-sl)  REC_ARGS="$REC_ARGS --cfg.model.recurrence.time-cond --cfg.step-loss-gamma 0.8"
               TRAIN_COMMIT=2b6d523 ;;  # adds step_loss_gamma
    vk-tc-pg)  REC_ARGS="$REC_ARGS --cfg.model.recurrence.time-cond --cfg.model.recurrence.depth-per-glimpse"
               TRAIN_COMMIT=caaa952 ;;  # adds depth_per_glimpse
    vk-tc-pg-sl)
               REC_ARGS="$REC_ARGS --cfg.model.recurrence.time-cond --cfg.model.recurrence.depth-per-glimpse"
               REC_ARGS="$REC_ARGS --cfg.step-loss-gamma 0.8"
               TRAIN_COMMIT=caaa952 ;;
    vk)        ;;
    vk-tc-srw) REC_ARGS="$REC_ARGS --cfg.model.recurrence.time-cond --cfg.model.recurrence.share-canvas-attn" ;;
    *) echo "unknown ARM=$ARM (vk-tc|vk-tc-sl|vk-tc-pg|vk-tc-pg-sl|vk|vk-tc-srw)" >&2; exit 1 ;;
esac
EXTRA_ARGS="--cfg.model.patcher-name uniform $REC_ARGS"
# =================

FOVI_COMMIT=c399d3b
# (no PYTORCH_COMMIT: TRAIN_COMMIT pins model + trainer together)

# Repo root, derived from this script's own location (slurm/runs/<group>/<run>.sh).
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

# Guard: distill loads the GATED DINOv3 teacher at startup. Without a token every job
# dies with 401 after queueing — refuse here instead.
source .envrc.grete >/dev/null
if [ -z "${HF_TOKEN:-}" ] && [ ! -f "${HF_HOME:-$HOME/.cache/huggingface}/token" ]; then
    echo "No HF token (run 'hf auth login' with an account granted access to" >&2
    echo "facebook/dinov3-vitb16-pretrain-lvd1689m). Not submitting." >&2
    exit 1
fi

mkdir -p "logs/$RUN_GROUP/$RUN_NAME/log"
export TASK RUN_GROUP RUN_NAME NGPU EXTRA_ARGS TRAIN_COMMIT FOVI_COMMIT
for v in $(compgen -v); do [[ "$v" == CFG_* || "$v" == OPT_* ]] && export "$v"; done

sbatch \
    --gpus-per-node=A100:$NGPU \
    --ntasks-per-node=$NGPU \
    --mem=$MEM \
    --time=$TIME \
    --array="$ARRAY" \
    --exclude=ggpu104 \
    --job-name="$RUN_NAME" \
    --output="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" \
    --error="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" \
    --export=ALL \
    slurm/harness_train.sbatch

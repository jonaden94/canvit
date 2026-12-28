#!/bin/bash
# exp56 (row 48, Jonathan 12-27): a reconstruction policy built LIKE THE GAZE HEAD, to start the gaze head from it.
# Recipe = exp42's PG arm (slurm/runs/exp42_policy_seeds/exp42.sh: policy only on a frozen exp38, PG with entropy target
# 5.0 per rollout, AdamW lr 4e-4, batch 64), changed where the gaze head needs it: backbone exp38 step-442368 (the gaze
# baseline's), retina fixed to cmf0.75_res65_cps6 (--cfg.retina), scorer input ln_feat + the gaze head's fixation
# history (--cfg.rl.history), so GazeConfig.init_policy_full takes every scorer weight. 5 chunks x 4096 = 20,480 steps,
# validation + checkpoint every 2048. Plan: canvit_claude/canvit/human_gaze/policy_pretraining_plan.md.
#
#   SEED=1 TRAIN_COMMIT=<sha> [GPU=H100 PARTITION=grete-h100:shared TAG=h100] bash slurm/runs/exp56_recon_policy/exp56.sh   # lane: ...
#
# ARRAY=<a-b%1> chunks to run (default 0-4%1); SMOKE=<n>: one short job of n steps (no array), validation at the end
# (n x 64 must be a multiple of the 4096-sample shard: n = 64, 128, ...).
set -euo pipefail

SEED="${SEED:?SEED=1..5}"
TRAIN_COMMIT="${TRAIN_COMMIT:?TRAIN_COMMIT=<canvit commit with --cfg.rl.history>}"
ENT="${ENT:-5.0}"
LR=0.0004
RUN_GROUP=jon_exp56_recon_policy
RUN_NAME="exp56-pg-e$ENT-hist-s$SEED${TAG:+-$TAG}"
TIME="${TIME:-0-01:30:00}"
NGPU=1
TASK=distill
LOGS=/mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit/logs
SEED_CKPT=$LOGS/jon_exp38_multi_retina/exp38-multi-retina-4gpu-lr2x-s1-decay0.1x-from360k/checkpoints/step-442368.pt
[ -f "$SEED_CKPT" ] || { echo "REFUSING: $SEED_CKPT missing"; exit 1; }

CFG_WANDB_PROJECT=$RUN_GROUP
CFG_SEED=$SEED
CFG_PEAK_LR=$LR               # no trainable task group; kept equal to the policy LR (as exp42)
CFG_WARMUP_STEPS=0
CFG_BATCH_SIZE_PER_GPU=64
CFG_STEPS_PER_JOB=4096        # ONE_JOB=1: one job of 20480 steps instead (the 2-job cap of grete:interactive)
CFG_VAL_EVERY=2048
CFG_LOG_EVERY=128
CFG_NUM_WORKERS="${WORKERS:-8}"
CFG_SEED_CKPT=$SEED_CKPT
CFG_RETINA=cmf0.75_res65_cps6
OPT_CKPT_EVERY=2048
ARRAY="${ARRAY:-0-4%1}"
if [ -n "${ONE_JOB:-}" ]; then CFG_STEPS_PER_JOB=20480; ARRAY=""; fi
if [ -n "${SMOKE:-}" ]; then
  CFG_STEPS_PER_JOB=$SMOKE; CFG_VAL_EVERY=$SMOKE; OPT_CKPT_EVERY=0; ARRAY=""
  RUN_NAME="$RUN_NAME-smoke$SMOKE"
fi
RETINAS="0.75 65 6 False 0.75 80 7 True 0.75 92 8 True 2.2 65 6 False 2.2 80 7 True 2.2 92 8 True 7.7 65 6 False 7.7 80 7 True 7.7 92 8 True"
MODEL_ARGS="--cfg.model.patcher-name foveated --cfg.model.foveated-patcher.fov 50 --cfg.model.foveated-patcher.retinas $RETINAS --cfg.model.foveated-patcher.arch-flag doubleres --cfg.model.foveated-patcher.rf-interp bilinear --cfg.model.foveated-patcher.conditioning.mode film --cfg.model.foveated-patcher.conditioning.film.fourier.num-features 256 --cfg.model.foveated-patcher.conditioning.film.fourier.sigma 4 --cfg.foveated-scale.fixed-scale 2.0"
POLICY="--preset policy_only --cfg.rl.second-branch none --cfg.rl.no-select-bn-eval --cfg.rl.policy-lr $LR --cfg.rl.policy-warmup-steps 0 --cfg.rl.policy-warmup-frac 0 --cfg.rl.policy-weight-decay 0.0001 --cfg.rl.policy-betas 0.9 0.999"
PG="--cfg.rl.objective pg --cfg.rl.entropy-alpha-min 1e-6 --cfg.rl.entropy-target $ENT --cfg.rl.entropy-update per_rollout --cfg.rl.alpha-lr 0.01"
# the gaze head's scorer: width 128, 3 block layers, 3 levels, 32 x 32 fixation cells, no input norm, + history
UNET="--cfg.rl.feature-groups ln_feat --cfg.rl.centers-per-axis 32 --cfg.policy-scorer-input-norm none --cfg.rl.policy-levels 3 --cfg.rl.width 128 --cfg.rl.block-layers 3 --cfg.rl.history"
EXTRA_ARGS="$POLICY $PG $UNET $MODEL_ARGS ${EXTRA_ARGS:-}"

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
mkdir -p "logs/$RUN_GROUP/$RUN_NAME/log"
export TASK RUN_GROUP RUN_NAME NGPU EXTRA_ARGS TRAIN_COMMIT
for v in $(compgen -v); do [[ "$v" == CFG_* || "$v" == OPT_* ]] && export "$v"; done
# the session shell's own SLURM_* variables must not reach the job
for v in $(compgen -v SLURM_); do unset "$v"; done

sbatch \
    --partition="${PARTITION:-grete:shared}" --gpus-per-node="${GPU:-A100}":1 --ntasks-per-node=1 --mem="${MEM:-128G}" \
    --time="$TIME" ${QOS:+--qos=$QOS} ${ARRAY:+--array=$ARRAY} \
    --exclude="${EXCLUDE:-ggpu103,ggpu104,ggpu114,ggpu149,ggpu151,ggpu195,ggpu211}" \
    --output="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" --error="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" \
    --export=ALL slurm/harness_train.sbatch

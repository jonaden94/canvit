#!/bin/bash
# exp47 (owner 2026-12-01): how does the search policy's gaze change with the reward? exp43's PG recipe 1:1
# (frozen exp38 step-360448, all 9 retinas, FiLM U-Nets 64/3/3, per-glimpse reward with running mean/std, supervise
# every, AdamW 4e-4 constant for head and policy, entropy target 4.0, batch 64, 5,000 steps, val every 500, no
# efference copy, no saccade cost); ONLY the policy's reward differs. Conditions:
#   exp43 pg-s1..3 (exists, the baseline, not rerun): fractional heatmap-KL drop, target-present trials only
#   diff      plain heatmap-KL drop (L_{t-1} - L_t), target-present trials only: the effect of the reward form alone
#   diff-pres-logit  diff-pres with the change of the LOGIT of p(correct answer) instead of p (added 2026-12-01)
#   pres      delta p(correct present/absent answer) on ALL trials, no heatmap reward: what presence alone does
#   diff-pres both: present trials (z(delta p) + z(KL drop)) / sqrt(2), absent trials z(delta p)
# z = running mean/std per saccade, separately for the heatmap reward, delta p on present and on absent trials.
# Submit: ARM=diff|pres|diff-pres SEED=1 TRAIN_COMMIT=<sha> bash slurm/runs/exp47_search_presence_reward/exp47.sh
set -euo pipefail

# === ESSENTIALS ===
ARM="${ARM:?ARM=diff|pres|diff-pres|diff-pres-logit}"
SEED="${SEED:?SEED}"
ENT=4.0
RUN_GROUP=jon_exp47_search_presence_reward
RUN_NAME=exp47-pg-$ARM-s$SEED
LR=0.0004                     # task head AND policy (one AdamW, two groups)
MAX_STEPS="${MAX_STEPS:-5000}"
STEPS_PER_JOB="${STEPS_PER_JOB:-5000}"   # ~2 h 15 min on production A100s
N_JOBS=$(( (MAX_STEPS + STEPS_PER_JOB - 1) / STEPS_PER_JOB ))
ARRAY="${ARRAY:-0-${N_JOBS}%1}"          # one spare task: resumes after a time limit, else exits at once
TIME="${TIME:-0-03:00:00}"
MEM=64G
NGPU=1                        # search is single-GPU only
TASK=search

# === config (exp43's, 1:1) ===
CFG_MODEL_REPO=/mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit/logs/jon_exp38_multi_retina/exp38-multi-retina-4gpu-lr2x-s1/checkpoints/step-360448.pt
[ -f "$CFG_MODEL_REPO" ] || { echo "REFUSING: $CFG_MODEL_REPO missing"; exit 1; }
CFG_WANDB_PROJECT=jon_exp47_search_presence_reward
CFG_SEED=$SEED
CFG_RETINA=all
CFG_BATCH_SIZE=64
CFG_MAX_STEPS=$MAX_STEPS
CFG_VAL_EVERY=500
CFG_NUM_WORKERS=8
CFG_PEAK_LR=$LR
CFG_WEIGHT_DECAY=0.0001
CFG_WARMUP_STEPS=0
CFG_LR_SCHEDULE=constant
CFG_SUPERVISE=every
CFG_HEAD_BLOCK_LAYERS=3
CFG_HEAD_LEVELS=3
OPT_N_STEPS=$STEPS_PER_JOB
OPT_RESUME=True
# color-jitter takes a value since d70eeb6 (None = the dataset default, False for COCO-Search18)
AUG="--cfg.aug.color-jitter True --cfg.aug.rotate --cfg.aug.affine --cfg.aug.autocontrast --cfg.aug.no-crop"
POLICY="--rl.block-layers 3 --rl.policy-levels 3 --rl.reward-center running_mean --rl.reward-scale running_std --rl.policy-lr $LR --rl.policy-weight-decay 0.0001 --rl.policy-betas 0.9 0.999 --rl.policy-warmup-steps 0 --rl.policy-warmup-frac 0"
PG="--rl.objective pg --rl.entropy-target $ENT --rl.entropy-alpha-min 1e-6 --rl.entropy-alpha-max None --rl.entropy-alpha-init None --rl.entropy-update per_rollout --rl.alpha-lr 0.01"
case "$ARM" in
  diff)      REWARD="--rl.reward difference" ;;
  pres)      REWARD="--rl.reward difference --rl.presence-reward only" ;;
  diff-pres) REWARD="--rl.reward difference --rl.presence-reward add" ;;
  diff-pres-logit) REWARD="--rl.reward difference --rl.presence-reward add --rl.presence-reward-form logit" ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
EXTRA_ARGS="$AUG $POLICY $PG $REWARD"
# =================

TRAIN_COMMIT="${TRAIN_COMMIT:?TRAIN_COMMIT=<commit with --rl.presence-reward>}"

# the main clone holds logs/ and the venv, also when this file is run from a worktree
cd /mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit
mkdir -p "logs/$RUN_GROUP/$RUN_NAME/log"
export TASK RUN_GROUP RUN_NAME NGPU EXTRA_ARGS TRAIN_COMMIT
for v in $(compgen -v); do [[ "$v" == CFG_* || "$v" == OPT_* ]] && export "$v"; done

sbatch \
    --gpus-per-node=A100:$NGPU \
    --ntasks-per-node=$NGPU \
    --mem=$MEM \
    --time=$TIME \
    --array="$ARRAY" \
    --output="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" \
    --error="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" \
    --export=ALL \
    slurm/harness_train.sbatch

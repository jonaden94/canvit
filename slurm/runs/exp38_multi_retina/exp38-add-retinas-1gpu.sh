#!/bin/bash
# exp38 ADD RETINAS — continue exp38 multi-retina on 1 GPU from step 270,336 with sparser retinas added
# (owner 2026-12-04). Question: do the new retinas train, and do the 9 old ones get worse?
#
# ARMS (same recipe, only the retina list differs):
#   control     the 9 exp38 retinas                                  seed: exp38 step-270336.pt
#   plus46      + res 46 (cps 4, force True) at cmf_a 0.75/2.2/7.7   seed: seeds/step-270336-plus46.pt
#   plus46-35   + res 46 and res 35 (cps 3, force True)              seed: seeds/step-270336-plus46-35.pt
# Every new retina has 115 patches and the patch centres of res 65 (same cmf_a); the shared kernel grid
# stays 22 x 22 (res 92). The seeds come from add_retinas.py: retina_embed gets one row per new retina,
# a copy of the res-65 row of the same cmf_a, and so do its AdamW moments. New retinas are APPENDED, so
# retinas 0-8 keep their indices; the retina order below must match the seed's.
# Compare an old retina at equal steps across arms (<retina>/scene_cos_*), not val_metric (it averages
# over each run's own retinas).
#
# RECIPE = exp40 round 3's control without a policy: seed = weights + exp38's AdamW state (exp_avg as is,
# exp_avg_sq x 3: 1-GPU / 4-GPU ratio measured 2026-11-24), constant LR 4e-4 (exp38's 8e-4 / sqrt(4)), no
# warmup, batch 64 on 1 GPU, step counter from 0 (= exp38 step 270,336). Each sample's retina is drawn
# uniformly from the run's list. W&B: project jon_exp38_multi_retina, a new run per arm.
# LENGTH: 50 x 4096 = 204,800 steps (owner: cancel when it stops changing).
#
# Submit: ARM=control|plus46|plus46-35 TRAIN_COMMIT=<main> bash slurm/runs/exp38_multi_retina/exp38-add-retinas-1gpu.sh
# Smoke:  SMOKE=1 ARM=... TRAIN_COMMIT=<main> bash ...   (512 steps, 64 val samples, no W&B, own run group)
set -euo pipefail

# === ESSENTIALS ===
ARM="${ARM:?ARM=control|plus46|plus46-35}"
RUN_GROUP=jon_exp38_multi_retina
SEED="${SEED:-1}"
RUN_NAME=exp38-add-retinas-1gpu-from270k-$ARM-s$SEED
QOS=""
ARRAY="${ARRAY:-0-49%1}"      # 50 x 4096 = 204,800 steps
TIME=0-01:30:00             # ~45 min training + ~5 min startup/val per chunk (smoke 2026-12-04: 0.66 s/step)
MEM=128G
NGPU=1
TASK=distill

# === config ===
CFG_WANDB_PROJECT=jon_exp38_multi_retina
CFG_SEED=$SEED
CFG_PEAK_LR=0.0004            # exp38's 8e-4 / sqrt(4 GPUs), as exp40 round 3
CFG_WARMUP_STEPS=0            # continuation: exp38's AdamW state is taken over
CFG_BATCH_SIZE_PER_GPU=64
CFG_STEPS_PER_JOB=4096        # no timeout signal reaches the job: a chunk over its walltime is lost whole
CFG_VAL_EVERY=4096
CFG_LOG_EVERY=512
CFG_NUM_WORKERS=8
L=/mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit/logs/jon_exp38_multi_retina
R9="0.75 65 6 False 0.75 80 7 True 0.75 92 8 True 2.2 65 6 False 2.2 80 7 True 2.2 92 8 True 7.7 65 6 False 7.7 80 7 True 7.7 92 8 True"
R46="0.75 46 4 True 2.2 46 4 True 7.7 46 4 True"
R35="0.75 35 3 True 2.2 35 3 True 7.7 35 3 True"
case "$ARM" in
  control)   RETINAS="$R9";            SEED_CKPT=$L/exp38-multi-retina-4gpu-lr2x-s1/checkpoints/step-270336.pt ;;
  plus46)    RETINAS="$R9 $R46";       SEED_CKPT=$L/seeds/step-270336-plus46.pt ;;
  plus46-35) RETINAS="$R9 $R46 $R35";  SEED_CKPT=$L/seeds/step-270336-plus46-35.pt ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
[ -f "$SEED_CKPT" ] || { echo "REFUSING: $SEED_CKPT missing"; exit 1; }
CFG_SEED_CKPT=$SEED_CKPT
if [ -n "${SMOKE:-}" ]; then
  RUN_GROUP=smoke_exp38_add_retinas; ARRAY=0; TIME=0-00:40:00
  CFG_STEPS_PER_JOB=512; CFG_VAL_EVERY=512; CFG_LOG_EVERY=64; CFG_N_VAL_SAMPLES=64
  export WANDB_MODE=disabled
  QOS="--qos=2h"   # the 2h QOS caps submitted jobs at 10 (every array task counts): smoke only
fi
MODEL_ARGS="--cfg.model.patcher-name foveated --cfg.model.foveated-patcher.fov 50 --cfg.model.foveated-patcher.retinas $RETINAS --cfg.model.foveated-patcher.arch-flag doubleres --cfg.model.foveated-patcher.rf-interp bilinear --cfg.model.foveated-patcher.conditioning.mode film --cfg.model.foveated-patcher.conditioning.film.fourier.num-features 256 --cfg.model.foveated-patcher.conditioning.film.fourier.sigma 4 --cfg.foveated-scale.fixed-scale 2.0"
EXTRA_ARGS="--cfg.seed-optimizer --cfg.seed-exp-avg-sq-scale 3.0 $MODEL_ARGS"
# =================

TRAIN_COMMIT="${TRAIN_COMMIT:?TRAIN_COMMIT=<main commit>}"

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
mkdir -p "logs/$RUN_GROUP/$RUN_NAME/log"
export TASK RUN_GROUP RUN_NAME NGPU EXTRA_ARGS TRAIN_COMMIT
for v in $(compgen -v); do [[ "$v" == CFG_* || "$v" == OPT_* ]] && export "$v"; done

sbatch ${QOS:-} \
    --gpus-per-node=A100:$NGPU \
    --ntasks-per-node=$NGPU \
    --mem=$MEM \
    --time=$TIME \
    --array="$ARRAY" \
    --output="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" \
    --error="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" \
    --export=ALL \
    slurm/harness_train.sbatch

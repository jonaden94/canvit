#!/bin/bash
# LR DECAY of the 15-retina run A and its 9-retina control C, each from its own best step (Jonathan 2026-12-24;
# record canvit_claude/canvit/active_pretraining/exp38_15retinas/README.md, row 44).
#
#   A  exp38-15retinas-4gpu-lr2x-s1-from303k, best at step 458,752 (.8783, mean scene_cos_norm_t9 of the 9 original retinas)
#   C  exp38-multi-retina-4gpu-lr2x-s1-main-from360k, best at step 401,408 (.8842)
# Recipe = exp38-multi-retina-4gpu-lr2x-decay0.1x.sh: 0.1x LR = 8e-5 constant, no warmup, RESUME_FROM (full state:
# weights, AdamW, step counter, shard schedule; only the LR is this run's), 10 x 8192 = 81,920 steps. Code and node setup as
# exp38-15retinas-constlr.sh (block 0 on the math SDPA kernel). NEW run dirs and NEW W&B runs; the A / C dirs are only read.
# Pick the result by its best eval, not its last.
#
# Submit: TRAIN_COMMIT=46640e5 bash slurm/runs/exp38_multi_retina/exp38-15retinas-decay0.1x.sh A|C
set -euo pipefail

ARM="${1:?usage: $0 A|C}"
RUN_GROUP=jon_exp38_multi_retina
SEED=1
TIME=0-02:15:00
PARTITION=grete               # whole node, 480G: see exp38-15retinas-constlr.sh
MEM=480G
NGPU=4
TASK=distill
ARRAY="${ARRAY_OVERRIDE:-0-9%1}"   # 10 x 8192
EXCLUDE=ggpu103,ggpu104,ggpu114,ggpu123,ggpu149,ggpu151,ggpu195,ggpu211   # 0:53 deaths; 114 GPU fault; 123 slow

CFG_WANDB_PROJECT=jon_exp38_multi_retina
CFG_SEED=$SEED
CFG_PEAK_LR=0.00008           # 0.1 x 8e-4
CFG_WARMUP_STEPS=0            # no warmup (the default is 100k)
CFG_BATCH_SIZE_PER_GPU=64
CFG_STEPS_PER_JOB=8192
CFG_VAL_EVERY=8192
CFG_LOG_EVERY=512
CFG_NUM_WORKERS=4
L=/mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit/logs/jon_exp38_multi_retina
R9="0.75 65 6 False 0.75 80 7 True 0.75 92 8 True 2.2 65 6 False 2.2 80 7 True 2.2 92 8 True 7.7 65 6 False 7.7 80 7 True 7.7 92 8 True"
R6="0.75 46 4 True 2.2 46 4 True 7.7 46 4 True 0.75 35 3 True 2.2 35 3 True 7.7 35 3 True"
case "$ARM" in
  A) RUN_NAME=exp38-15retinas-4gpu-lr2x-s$SEED-decay0.1x-from458k; RETINAS="$R9 $R6"
     FROM_CKPT=$L/exp38-15retinas-4gpu-lr2x-s1-from303k/checkpoints/step-458752.pt ;;
  C) RUN_NAME=exp38-multi-retina-4gpu-lr2x-s$SEED-main-decay0.1x-from401k; RETINAS="$R9"
     FROM_CKPT=$L/exp38-multi-retina-4gpu-lr2x-s1-main-from360k/checkpoints/step-401408.pt ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
[ -f "$FROM_CKPT" ] || { echo "REFUSING: $FROM_CKPT missing"; exit 1; }
CFG_RESUME_FROM=$FROM_CKPT
EXTRA_ARGS="--cfg.model.patcher-name foveated --cfg.model.foveated-patcher.fov 50 --cfg.model.foveated-patcher.retinas $RETINAS --cfg.model.foveated-patcher.arch-flag doubleres --cfg.model.foveated-patcher.rf-interp bilinear --cfg.model.foveated-patcher.conditioning.mode film --cfg.model.foveated-patcher.conditioning.film.fourier.num-features 256 --cfg.model.foveated-patcher.conditioning.film.fourier.sigma 4 --cfg.foveated-scale.fixed-scale 2.0 --cfg.init-backbone-from-teacher"

TRAIN_COMMIT="${TRAIN_COMMIT:?TRAIN_COMMIT=<main commit>}"

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
[ ! -e "logs/$RUN_GROUP/$RUN_NAME/checkpoints" ] || [ -n "${ALLOW_EXISTING:-}" ] || { echo "REFUSING: logs/$RUN_GROUP/$RUN_NAME/checkpoints exists (ALLOW_EXISTING=1 to resume it)"; exit 1; }
mkdir -p "logs/$RUN_GROUP/$RUN_NAME/log"
export TASK RUN_GROUP RUN_NAME NGPU EXTRA_ARGS TRAIN_COMMIT
for v in $(compgen -v); do [[ "$v" == CFG_* || "$v" == OPT_* ]] && export "$v"; done

sbatch \
    --partition=$PARTITION \
    --gpus-per-node=A100:$NGPU \
    --ntasks-per-node=$NGPU \
    --mem=$MEM \
    --time=$TIME \
    --exclude=$EXCLUDE \
    --array="$ARRAY" \
    --output="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" \
    --error="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" \
    --export=ALL \
    slurm/harness_train.sbatch

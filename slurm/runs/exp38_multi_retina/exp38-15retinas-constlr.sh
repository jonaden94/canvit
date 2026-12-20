#!/bin/bash
# exp38 WITH 15 RETINAS + 9-RETINA CONTROL, both at exp38's constant LR to step 565,248, no decay
# (Jonathan 2026-12-19; record canvit_claude/canvit/active_pretraining/exp38_15retinas/README.md, row 44).
#
#   A  exp38-multi-retina-4gpu-lr2x-s1 step-303104 + the 6 plus46-35 retinas (seeds/step-303104-plus46-35.pt, made by
#      add_retinas.py: new retina_embed rows and their AdamW moments copied from res 65 of the same cmf_a; old 9
#      bit-identical). 303,104 -> 565,248 = 32 x 8192.
#   C  the 9-retina control: exp38 step-360448 as is. 360,448 -> 565,248 = 25 x 8192.
# Both: exp38's recipe 1:1 (4-GPU DDP, 4 x 64, lr 8e-4 = exp38's constant LR past its 100k warmup, same model flags,
# chunk 8192), continued by RESUME_FROM (full state: weights, AdamW, step counter, shard schedule; LR from this config),
# each in a NEW run dir and a NEW W&B run forked from exp38's 33gy6d4a at the start step, so no exp38 folder is written.
# Only differences to exp38: the retina list (A) and current main's code, i.e. backbone block 0 on the math SDPA kernel
# (exp38 ran flash; Jonathan's choice) and validation of every job's final weights.
#
# Submit: bash slurm/runs/exp38_multi_retina/exp38-15retinas-constlr.sh A|C
set -euo pipefail

ARM="${1:?usage: $0 A|C}"
RUN_GROUP=jon_exp38_multi_retina
SEED=1
TIME=0-02:15:00               # exp38 chunk: 99 min (86 min training, 1 min val); + math block 0, 15-retina val, 1st-job val
# Whole grete node, 480G (12-20): 512G fits only the 1 TB nodes (a 512 GB node offers ~485G); same billing as 4 A100 on
# grete:shared. 40 GB cards suffice: peak GPU memory 22 GB (exp38, 4 GPU) and 21 GB (15 retinas, row 10); node RAM in use at most 15 % of ggpu201's 1 TB (~155 GB; W&B system stats).
PARTITION=grete
MEM=480G
NGPU=4
TASK=distill
EXCLUDE=ggpu103,ggpu104,ggpu149,ggpu151,ggpu195,ggpu211   # nodes with 0:53 deaths since 12-17 (grete-cluster skill)

CFG_WANDB_PROJECT=jon_exp38_multi_retina
CFG_SEED=$SEED
CFG_PEAK_LR=0.0008            # exp38 lr2x; default warmup 100k is long past, so constant 8e-4
CFG_BATCH_SIZE_PER_GPU=64
CFG_STEPS_PER_JOB=8192
CFG_VAL_EVERY=8192
CFG_LOG_EVERY=512
CFG_NUM_WORKERS=4
L=/mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit/logs/jon_exp38_multi_retina
R9="0.75 65 6 False 0.75 80 7 True 0.75 92 8 True 2.2 65 6 False 2.2 80 7 True 2.2 92 8 True 7.7 65 6 False 7.7 80 7 True 7.7 92 8 True"
R6="0.75 46 4 True 2.2 46 4 True 7.7 46 4 True 0.75 35 3 True 2.2 35 3 True 7.7 35 3 True"
case "$ARM" in
  A) RUN_NAME=exp38-15retinas-4gpu-lr2x-s$SEED-from303k; RETINAS="$R9 $R6"; ARRAY="0-31%1"
     FROM_CKPT=$L/seeds/step-303104-plus46-35.pt ;;
  C) RUN_NAME=exp38-multi-retina-4gpu-lr2x-s$SEED-main-from360k; RETINAS="$R9"; ARRAY="0-24%1"
     FROM_CKPT=$L/exp38-multi-retina-4gpu-lr2x-s1/checkpoints/step-360448.pt ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
ARRAY="${ARRAY_OVERRIDE:-$ARRAY}"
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

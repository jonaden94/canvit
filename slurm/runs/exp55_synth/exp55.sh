#!/bin/bash
# exp55: pretrain exp54's gaze model (recipe TSW) on SYNTHETIC scanpaths (canvit.gaze.synth: a policy's own scanpaths on
# pictures without human gaze), then fine-tune on MIT1003 with exp54 INIT_GAZE=<this run's best.pt>. One job = one part.
# Plan: canvit_claude/canvit/human_gaze/synthetic_pretraining_plan.md. Pool: datasets/human_scanpaths/gaze_pool_synth.
#
#   SET=SYN_EXP42 SEED=1 TRAIN_COMMIT=<sha> PART=2400 bash slurm/runs/exp55_synth/exp55.sh   # lane: <1-4> <name>, <reason>
#
# Recipe = exp54 arm TSW: backbone exp38 step-442368 tuned at 1e-5, weight decay 0.1, policy lr 3e-3, 16 fixations.
# best.pt = best IG on the set's val pictures (synthetic; no human data chooses anything here).
# GPU=H100 PARTITION=grete-h100:shared TAG=h100: run on an H100 (as exp54; default A100 on grete:shared).
# PART=<n>: this job trains at most n steps; AFTER=<jobid>: start when that job has ended (resume from the last checkpoint).
set -euo pipefail

SET="${SET:?SET=SYN_EXP42|SYN_SHUF}"
SEED="${SEED:?SEED=1..3}"
TRAIN_COMMIT="${TRAIN_COMMIT:?TRAIN_COMMIT=<canvit commit>}"
LR="${LR:-3e-3}"
STEPS="${STEPS:-8000}"
TIME="${TIME:-0-02:00:00}"
RUN_GROUP=jon_exp55_synth
RUN_NAME="exp55-TSW-$SET-lr$LR-s$SEED${TAG:+-$TAG}"
NGPU=1
TASK=gaze
LOGS=/mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit/logs
EXP38=$LOGS/jon_exp38_multi_retina

CFG_WANDB_PROJECT=$RUN_GROUP
CFG_SEED=$SEED
CFG_PEAK_LR=$LR
CFG_MAX_STEPS=$STEPS
CFG_POOL=/mnt/vast-nhr/projects/nib00021/jonathan/datasets/human_scanpaths/gaze_pool_synth
CFG_SETS=$SET
CFG_MAX_FIXATIONS="${MAX_FIX:-16}"
CFG_VAL_EVERY="${VAL_EVERY:-500}"
CFG_BACKBONE_LR=1e-5
CFG_WEIGHT_DECAY=0.1
OPT_RESUME=True
OPT_N_STEPS="${PART:-}"
CFG_MODEL_REPO=$EXP38/exp38-multi-retina-4gpu-lr2x-s1-decay0.1x-from360k/checkpoints/step-442368.pt
EXTRA_ARGS="${EXTRA_ARGS:-}"
for f in "$CFG_MODEL_REPO" "$CFG_POOL/$SET/stimuli.hdf5"; do
  [ -f "$f" ] || { echo "REFUSING: $f missing"; exit 1; }
done

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
mkdir -p "logs/$RUN_GROUP/$RUN_NAME/log"
export TASK RUN_GROUP RUN_NAME NGPU EXTRA_ARGS TRAIN_COMMIT HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for v in $(compgen -v); do [[ "$v" == CFG_* || "$v" == OPT_* ]] && export "$v"; done
# the session shell's own SLURM_* variables must not reach the job
for v in $(compgen -v SLURM_); do unset "$v"; done

sbatch \
    --partition="${PARTITION:-grete:shared}" --gpus-per-node="${GPU:-A100}":1 --ntasks-per-node=1 --mem="${MEM:-64G}" --time="$TIME" ${QOS:+--qos=$QOS} ${AFTER:+--dependency=afterany:$AFTER} \
    --exclude="${EXCLUDE:-ggpu103,ggpu104,ggpu114,ggpu149,ggpu151,ggpu195,ggpu211}" \
    --output="logs/$RUN_GROUP/$RUN_NAME/log/job-%j.log" --error="logs/$RUN_GROUP/$RUN_NAME/log/job-%j.log" \
    --export=ALL slurm/harness_train.sbatch

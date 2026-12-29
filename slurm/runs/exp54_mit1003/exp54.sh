#!/bin/bash
# exp54: exp53's gaze model on MIT1003, for the comparison with DeepGaze III (DeepGaze's 10 folds) and with Valentin's model
# (the ScanDiff split 702/150/151). One job = one run. Pool: datasets/human_scanpaths/gaze_pool_mit1003 (canvit/gaze/pool.py mit1003).
#
#   ARM=TS FOLD=0 SEED=1 TRAIN_COMMIT=<sha> bash slurm/runs/exp54_mit1003/exp54.sh   # lane: <1-4> <name>, <reason>
#
# FOLD: 0-9 (MIT1003_f<k>: test = DeepGaze block k, validation = block k-1) or scandiff (MIT1003_scandiff).
# ARM: as exp53 (frozen backbone exp38 step-442368 unless said)
#   E   the person's glimpses + history          EW  as E, weight decay 0.1 (default 0.01)
#   TS  as E, backbone tuned (1e-5) from step 0  TSW as TS, weight decay 0.1
#   G   DINOv3 features of the sharp picture + history (DeepGaze-like reference from our parts)
#   R0 / R1  as E on backbone step-360448 with a fresh policy / with the inner layers of exp42's reconstruction policy
#   P64 / P64N  as E with a head in run 7's search-policy shape (width 64, 3 blocks, 3 levels, FiLM of width 64 fed a zero
#            cue), with / without the centre-bias term: a head to start a search policy from (row 50,
#            canvit_claude/canvit/search/human_pretrained_policy/plan.md). The final head: FOLD=scandiff TAG=trtest
#            EXTRA_ARGS="--cfg.train-splits train test" (every picture but ScanDiff's 150 validation ones).
# Every scanpath is replayed in full (MAX_FIX=16 = MIT1003's longest), so every fixation DeepGaze scores is scored.
# GPU=H100 PARTITION=grete-h100:shared: run on an H100 (bf16 as on the A100; default A100 on grete:shared).
# PART=<n>: this job trains at most n steps; AFTER=<jobid>: start when that job has ended (resume from the last checkpoint).
# INIT_GAZE=<gaze .pt> INIT_TAG=<name>: start backbone + whole gaze head from that gaze checkpoint (--cfg.seed-ckpt, fresh
# optimizer), e.g. a pretraining on synthetic scanpaths (exp55); the run name gets -init<INIT_TAG>.
# INIT_POLICY=<policy .pt> INIT_TAG=<name>: start EVERY scorer weight of the gaze head from a policy built like it
# (--cfg.init-policy + --cfg.init-policy-full), e.g. exp56's reconstruction policy (F-RL).
set -euo pipefail

ARM="${ARM:?ARM=E|EW|TS|TSW|G|R0|R1}"
FOLD="${FOLD:?FOLD=0..9|scandiff}"
SEED="${SEED:?SEED=1..3}"
TRAIN_COMMIT="${TRAIN_COMMIT:?TRAIN_COMMIT=<canvit commit>}"
LR="${LR:-3e-3}"
STEPS="${STEPS:-4000}"
TIME="${TIME:-0-02:00:00}"
case "$FOLD" in [0-9]) SET=MIT1003_f$FOLD ;; scandiff) SET=MIT1003_scandiff ;; *) echo "unknown FOLD $FOLD"; exit 1 ;; esac
INIT_GAZE="${INIT_GAZE:-}"
if [ -n "$INIT_GAZE" ] && [ -z "${INIT_TAG:-}" ]; then echo "REFUSING: INIT_GAZE needs INIT_TAG (run name)"; exit 1; fi
INIT_POLICY="${INIT_POLICY:-}"
if [ -n "$INIT_POLICY" ] && [ -z "${INIT_TAG:-}" ]; then echo "REFUSING: INIT_POLICY needs INIT_TAG (run name)"; exit 1; fi
if [ -n "$INIT_POLICY" ] && [ -n "$INIT_GAZE" ]; then echo "REFUSING: INIT_POLICY and INIT_GAZE together"; exit 1; fi
RUN_GROUP=jon_exp54_mit1003
RUN_NAME="exp54-$ARM-$SET-lr$LR-s$SEED${INIT_TAG:+-init$INIT_TAG}${TAG:+-$TAG}"
NGPU=1
TASK=gaze
LOGS=/mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit/logs
EXP38=$LOGS/jon_exp38_multi_retina

CFG_WANDB_PROJECT=$RUN_GROUP
CFG_SEED=$SEED
CFG_PEAK_LR=$LR
CFG_MAX_STEPS=$STEPS
CFG_POOL=/mnt/vast-nhr/projects/nib00021/jonathan/datasets/human_scanpaths/gaze_pool_mit1003
CFG_SETS=$SET
CFG_MAX_FIXATIONS="${MAX_FIX:-16}"
CFG_VAL_EVERY="${VAL_EVERY:-250}"
OPT_RESUME=True
OPT_N_STEPS="${PART:-}"
CFG_MODEL_REPO=$EXP38/exp38-multi-retina-4gpu-lr2x-s1-decay0.1x-from360k/checkpoints/step-442368.pt
CFG_SEED_CKPT=$INIT_GAZE
EXTRA_ARGS="${EXTRA_ARGS:-}"
case "$ARM" in
  E)   ;;
  EW)  CFG_WEIGHT_DECAY=0.1 ;;
  TS)  CFG_BACKBONE_LR=1e-5 ;;
  TSW) CFG_BACKBONE_LR=1e-5; CFG_WEIGHT_DECAY=0.1 ;;
  G)   CFG_FEATURES=dinov3 ;;
  P64|P64N)
      CFG_WIDTH=64; CFG_BLOCK_LAYERS=3; CFG_LEVELS=3; CFG_FILM_COND_DIM=64
      [ "$ARM" = P64N ] && EXTRA_ARGS="$EXTRA_ARGS --cfg.no-centre-bias-term" ;;
  R0|R1)
      CFG_MODEL_REPO=$EXP38/exp38-multi-retina-4gpu-lr2x-s1/checkpoints/step-360448.pt
      if [ "$ARM" = R1 ]; then
        CFG_INIT_POLICY=$LOGS/jon_exp42_policy_seeds/exp42-p2l3-pg-e5.0-s$SEED-lr0.1x-from40960/checkpoints/step-57344.pt
        # exp53's constants (R0's / R1's feature size at step 0 on AVS + Wilming training scanpaths), one per seed
        case "$SEED" in 1) CFG_INIT_POLICY_SCALE=0.08995 ;; 2) CFG_INIT_POLICY_SCALE=0.14464 ;; 3) CFG_INIT_POLICY_SCALE=0.08986 ;;
          *) echo "REFUSING: no scale measured for seed $SEED"; exit 1 ;; esac
      fi ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
if [ -n "$INIT_POLICY" ]; then
  [ -z "${CFG_INIT_POLICY:-}" ] || { echo "REFUSING: INIT_POLICY with arm $ARM (has its own policy)"; exit 1; }
  CFG_INIT_POLICY=$INIT_POLICY; EXTRA_ARGS="$EXTRA_ARGS --cfg.init-policy-full"   # a bare flag: tyro refuses "True" here
fi
for f in "$CFG_MODEL_REPO" "${CFG_INIT_POLICY:-}" "$CFG_SEED_CKPT" "$CFG_POOL/$SET/stimuli.hdf5"; do
  [ -z "$f" ] || [ -f "$f" ] || { echo "REFUSING: $f missing"; exit 1; }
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

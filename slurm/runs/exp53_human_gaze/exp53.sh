#!/bin/bash
# exp53: a fixation policy trained on human free-viewing scanpaths (docs/gaze.md). One job = one run.
#
#   ARM=E SEED=1 TRAIN_COMMIT=<sha> bash slurm/runs/exp53_human_gaze/exp53.sh   # lane: <1-4> <name>, <reason>
#
# ARM (frozen backbone, exp38 step-442368):
#   B  no picture, history only            C  first glimpse only, no history     D  first glimpse + history
#   E  the person's glimpses + history     F2 as E, later glimpses from where someone looked on another picture
#   G  DINOv3 features of the sharp picture + history     EM  as E, training samples mirrored left-right with probability 1/2
#   EW  as E, weight decay 0.1 (default 0.01)
#   R0 / R1  arm E on backbone step-360448 with a fresh policy / with the inner layers of exp42's reconstruction policy (same seed, 1-3)
#   TS arm E's recipe with the backbone tuned (1e-5) from step 0 (control: E)
#   T  arm E's finished run (SEED_CKPT, default E's best of this seed) with the backbone tuned too;  T0 the same extra steps, backbone frozen
# A run continues from its last checkpoint (one per validation) when the same command is submitted again. PART=4000: this job
# trains at most 4000 steps (of STEPS); AFTER=<jobid>: start when that job has ended. So two jobs of < 2 h make one long run.
# FRAC=0.1: 10 % of the training pictures. LR, STEPS: one value for all arms, chosen on E.
set -euo pipefail

ARM="${ARM:?ARM=B|C|D|E|EM|EW|F2|G|R0|R1|T|T0|TS}"
SEED="${SEED:?SEED=1..3}"
TRAIN_COMMIT="${TRAIN_COMMIT:?TRAIN_COMMIT=<canvit commit>}"
LR="${LR:-1e-4}"
STEPS="${STEPS:-8000}"
FRAC="${FRAC:-1.0}"
TIME="${TIME:-0-02:00:00}"
RUN_GROUP=jon_exp53_human_gaze
RUN_NAME="exp53-$ARM-lr$LR$([ "$FRAC" = 1.0 ] || echo "-frac$FRAC")-s$SEED${TAG:+-$TAG}"
NGPU=1
TASK=gaze
LOGS=/mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit/logs
EXP38=$LOGS/jon_exp38_multi_retina

CFG_WANDB_PROJECT=$RUN_GROUP
CFG_SEED=$SEED
CFG_PEAK_LR=$LR
CFG_MAX_STEPS=$STEPS
CFG_TRAIN_FRACTION=$FRAC
CFG_POOL="${POOL:-}"  # empty: the default pool (gaze_pool_v1); another pool needs its own TAG
[ -z "$CFG_POOL" ] || [ -n "${TAG:-}" ] || { echo "REFUSING: POOL=$CFG_POOL needs a TAG (run name)"; exit 1; }
OPT_RESUME=True
OPT_N_STEPS="${PART:-}"
CFG_MODEL_REPO=$EXP38/exp38-multi-retina-4gpu-lr2x-s1-decay0.1x-from360k/checkpoints/step-442368.pt
EXTRA_ARGS="${EXTRA_ARGS:-}"
case "$ARM" in
  B)  CFG_GLIMPSES=none ;;
  C)  CFG_GLIMPSES=start; EXTRA_ARGS="--cfg.no-history $EXTRA_ARGS" ;;
  D)  CFG_GLIMPSES=start ;;
  E)  ;;
  EM) EXTRA_ARGS="--cfg.mirror $EXTRA_ARGS" ;;  # a plain flag: "--cfg.mirror True" is refused
  EW) CFG_WEIGHT_DECAY=0.1 ;;
  F2) CFG_GLIMPSES=other_picture ;;
  G)  CFG_FEATURES=dinov3 ;;
  R0|R1)
      CFG_MODEL_REPO=$EXP38/exp38-multi-retina-4gpu-lr2x-s1/checkpoints/step-360448.pt
      if [ "$ARM" = R1 ]; then
        CFG_INIT_POLICY=$LOGS/jon_exp42_policy_seeds/exp42-p2l3-pg-e5.0-s$SEED-lr0.1x-from40960/checkpoints/step-57344.pt
        # size of R0's features / R1's at step 0 (summed absolute size, 32 training scanpaths), one constant per seed
        case "$SEED" in 1) CFG_INIT_POLICY_SCALE=0.08995 ;; 2) CFG_INIT_POLICY_SCALE=0.14464 ;; 3) CFG_INIT_POLICY_SCALE=0.08986 ;;
          *) echo "REFUSING: no scale measured for seed $SEED"; exit 1 ;; esac
      fi ;;
  T|T0)
      # default: arm E's best checkpoint of the same seed (the 4,000-step core run at 3e-3)
      CFG_SEED_CKPT=${SEED_CKPT:-$LOGS/$RUN_GROUP/exp53-E-lr3e-3-s$SEED-4k/checkpoints/best.pt}
      [ "$ARM" = T0 ] || CFG_BACKBONE_LR=1e-5 ;;
  TS) CFG_BACKBONE_LR=1e-5 ;;  # arm E from scratch (fresh policy) with the backbone tuned from step 0; its control is E
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
for f in "$CFG_MODEL_REPO" "${CFG_INIT_POLICY:-}" "${CFG_SEED_CKPT:-}"; do
  [ -z "$f" ] || [ -f "$f" ] || { echo "REFUSING: $f missing"; exit 1; }
done

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
mkdir -p "logs/$RUN_GROUP/$RUN_NAME/log"
export TASK RUN_GROUP RUN_NAME NGPU EXTRA_ARGS TRAIN_COMMIT HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for v in $(compgen -v); do [[ "$v" == CFG_* || "$v" == OPT_* ]] && export "$v"; done
# the session shell's own SLURM_* variables must not reach the job
for v in $(compgen -v SLURM_); do unset "$v"; done

sbatch \
    --gpus-per-node=A100:1 --ntasks-per-node=1 --mem="${MEM:-64G}" --time="$TIME" ${QOS:+--qos=$QOS} ${AFTER:+--dependency=afterany:$AFTER} \
    --exclude="${EXCLUDE:-ggpu103,ggpu104,ggpu149,ggpu151,ggpu195,ggpu211}" \
    --output="logs/$RUN_GROUP/$RUN_NAME/log/job-%j.log" --error="logs/$RUN_GROUP/$RUN_NAME/log/job-%j.log" \
    --export=ALL slurm/harness_train.sbatch

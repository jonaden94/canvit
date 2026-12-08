#!/bin/bash
# exp50 (Jonathan 2026-12-07, chat): visual search with retinas trained TOGETHER vs ALONE. Backbone: exp38 add-retinas
# plus46-35 step-167936 (frozen; 15 retinas = exp38's 9 + res46 x 3 + res35 x 3; no best.pt, Jonathan chose this
# step). Class-cued COCO-Search18 with exp43's PG recipe 1:1 (FiLM U-Nets 64/3/3, per-glimpse reward with running
# mean/std, supervise every, AdamW 4e-4 constant for head and policy, batch 64, 4 glimpses, 5,000 steps, val every
# 500, Haoze's augmentations), ONLY the reward as exp47's "pres" arm: delta p(correct present/absent answer) on all
# trials, no heatmap reward.
# Arms: ARM=joint      all 15 retinas, one drawn per training sample; every val runs all 15 (mean -> best.pt)
#       ARM=<retina>   that retina alone (e.g. cmf0.75_res65_cps6), for training and val
# ENT=4.0|4.9 (PG entropy target; both sets, Jonathan 2026-12-07), SEED=1|2. Run name exp50-<arm>-e<ENT>-s<SEED>.
# Record: canvit_claude/canvit/active_pretraining/exp50_retinas_joint_vs_single.md (smokes, cost, waves).
# Human-likeness eval during training (c2, main 780d460; logging only, val/human/*): every 1000 steps for every arm
#   (canvit_manager 2026-12-08), default below; HUMANLIKE_ARGS="" = off. A100 cost per eval (c2, smoke 17849575):
#   joint 383 s cold / ~221 s, single 34 s / 22 s; needs >= 16 CPUs (pysaliency calibration workers).
# Submit: ARM=joint ENT=4.0 SEED=1 TRAIN_COMMIT=<sha> [QOS=2h] bash slurm/runs/exp50_retinas_joint_vs_single/exp50.sh
# PRINT_ARGS=1 ARM=... ENT=... SEED=... bash ... -> print EXTRA_ARGS and exit (the smoke runs these)
set -euo pipefail

RETINAS="cmf0.75_res65_cps6 cmf0.75_res80_cps7 cmf0.75_res92_cps8 cmf2.2_res65_cps6 cmf2.2_res80_cps7 cmf2.2_res92_cps8
 cmf7.7_res65_cps6 cmf7.7_res80_cps7 cmf7.7_res92_cps8 cmf0.75_res46_cps4 cmf2.2_res46_cps4 cmf7.7_res46_cps4
 cmf0.75_res35_cps3 cmf2.2_res35_cps3 cmf7.7_res35_cps3"
ARM="${ARM:?ARM=joint|<one of the 15 retinas>}"
SEED="${SEED:?SEED}"
ENT="${ENT:?ENT=4.0|4.9}"
if [ "$ARM" = joint ]; then RETINA=all
elif [[ " $(echo $RETINAS) " == *" $ARM "* ]]; then RETINA=$ARM
else echo "unknown ARM $ARM (joint or one of: $(echo $RETINAS))"; exit 1; fi
RUN_GROUP=jon_exp50_retinas_joint_vs_single
RUN_NAME=exp50-$ARM-e$ENT-s$SEED
LR=0.0004                     # task head AND policy (one AdamW, two groups)
MAX_STEPS="${MAX_STEPS:-5000}"
STEPS_PER_JOB="${STEPS_PER_JOB:-2500}"
N_JOBS=$(( (MAX_STEPS + STEPS_PER_JOB - 1) / STEPS_PER_JOB ))
ARRAY="${ARRAY:-0-${N_JOBS}%1}"          # one spare task: resumes after a time limit, else exits at once
# smoke 17845481 (A100 80 GB, bf16): train 0.77-0.82 s/step in both arms; val joint (15 retinas) ~170 s warm / 450 s cold,
# single ~11 s / 45 s; start-up ~3 min. Per 2,500-step task: joint ~0.95 h, single ~0.65 h; + human eval (3 per task at
# N=1000): hook smoke 17850140 (A100 40 GB): joint 403 s cold / 259 s, single 105 s cold / 22 s -> per task joint
# ~1.2 h, single ~0.7 h in --time 1:45 / 1:00
if [ "$ARM" = joint ]; then TIME="${TIME:-01:45:00}"; else TIME="${TIME:-01:00:00}"; fi
MEM=64G
NGPU=1                        # search is single-GPU only
TASK=search
HUMANLIKE_ARGS="${HUMANLIKE_ARGS---opts.human-eval-every 1000 --opts.human-eval-data /mnt/vast-nhr/projects/nib00021/jonathan/datasets/human_scanpaths/online_eval/cs18_fitscore_tp_100x5_s0.pt}"

# === config (exp43's, 1:1, except backbone, retinas and reward) ===
CFG_MODEL_REPO=/mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit/logs/jon_exp38_multi_retina/exp38-add-retinas-1gpu-from270k-plus46-35-s1/checkpoints/step-167936.pt
[ -f "$CFG_MODEL_REPO" ] || { echo "REFUSING: $CFG_MODEL_REPO missing"; exit 1; }
CFG_WANDB_PROJECT=$RUN_GROUP
CFG_SEED=$SEED
CFG_RETINA=$RETINA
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
OPT_N_STEPS=$STEPS_PER_JOB    # per array task; the next task resumes from the last checkpoint
OPT_RESUME=True
AUG="--cfg.aug.color-jitter True --cfg.aug.rotate --cfg.aug.affine --cfg.aug.autocontrast --cfg.aug.no-crop"
POLICY="--rl.block-layers 3 --rl.policy-levels 3 --rl.reward-center running_mean --rl.reward-scale running_std --rl.policy-lr $LR --rl.policy-weight-decay 0.0001 --rl.policy-betas 0.9 0.999 --rl.policy-warmup-steps 0 --rl.policy-warmup-frac 0"
PG="--rl.objective pg --rl.entropy-target $ENT --rl.entropy-alpha-min 1e-6 --rl.entropy-alpha-max None --rl.entropy-alpha-init None --rl.entropy-update per_rollout --rl.alpha-lr 0.01"
REWARD="--rl.reward difference --rl.presence-reward only"   # exp47 "pres"
EXTRA_ARGS="$AUG $POLICY $PG $REWARD $HUMANLIKE_ARGS"
# =================
if [ -n "${PRINT_ARGS:-}" ]; then
  echo "--cfg.model-repo $CFG_MODEL_REPO --cfg.seed $SEED --cfg.retina $RETINA --cfg.batch-size 64 --cfg.max-steps $MAX_STEPS --cfg.val-every 500 --cfg.num-workers 8 --cfg.peak-lr $LR --cfg.weight-decay 0.0001 --cfg.warmup-steps 0 --cfg.lr-schedule constant --cfg.supervise every --cfg.head-block-layers 3 --cfg.head-levels 3 $EXTRA_ARGS"
  exit 0
fi

TRAIN_COMMIT="${TRAIN_COMMIT:?TRAIN_COMMIT=<canvit main commit>}"

# the main clone holds logs/ and the venv, also when this file is run from a worktree
cd /mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit
mkdir -p "logs/$RUN_GROUP/$RUN_NAME/log"
export TASK RUN_GROUP RUN_NAME NGPU EXTRA_ARGS TRAIN_COMMIT
for v in $(compgen -v); do [[ "$v" == CFG_* || "$v" == OPT_* ]] && export "$v"; done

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

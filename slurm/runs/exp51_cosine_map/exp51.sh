#!/bin/bash
# exp51 (row 15 plan B, Jonathan 2026-12-08): prompt-cued search with the zero-shot cosine map INSIDE the model.
# Heatmap logits = FiLM head + w_h * c, presence = head + w_p * max(c) + b_p (one set per prompt type), the policy
# reads c as one more channel; c = cos(scene head(CURRENT canvas), prompt raw vector). Everything trains (Jonathan:
# one arm, nothing frozen): exp48-v5-vmix's recipe 1:1 (basic-v5, visual share 0.5, tokens 2x2, ft2a groups:
# backbone + prompt modules 1e-5, heads + policy 4e-4; block 0 on math by default) + --cfg.prompt.cosine-map, the
# scene head in the backbone group (1e-5), (w_h, w_p, b_p) from the training fit (config default), and the
# cosine baseline's metrics as the drift monitor (--cfg.prompt.eval-cosine-baseline: found_cos*, presence_auc_cos on
# the current canvas). COCO-Search18 split1 valid at every val (cfg.eval_cs18, default on; keys cs18/...).
# Smoke 17851182 (A100 3g.40gb slice of an 80 GB card, f628dfe): step 0 heatmap argmax = cosine argmax on every key;
# 1.15 s/step on the slice; release val ~14 min on the slice, CS18 pass ~55 s.
# Record: canvit_claude/canvit/search/zeroshot_improve/README.md (plan B, smoke, result).
# Arms: ARM=cosmap (default; run exp51-cosmap-v5-s<seed>) | cosmap-distill (row 15 C1: + the distill loss, DINOv3 patch
#   features of the scene from the canvas, weight 1; reason in the record) | residual-distill (row 15 exp51b = cosmap-distill + residual policy, Jonathan
#   2026-12-08: policy logits = learned (output conv zero-init) + w_pi * c, no inhibition of return; w_pi fixed per prompt
#   type so that softmax(w_pi * c) has entropy 4.0 on training trials (sweeps 17858619 / 17858620: 100.3 text / 58.3
#   picture), entropy target ENT 4.0 (Jonathan's option (c)); record canvit_claude/canvit/search/zeroshot_improve/)
#   | residual-learn-distill (row 15 exp51c, Jonathan 2026-12-08: = residual-distill with log w_pi LEARNED per prompt type,
#   init log 100.3 / log 58.3, policy group)
#   | cosmap-distill-nocond (row 17 exp51d, c2, canvit_manager 2026-12-08: = cosmap-distill with NO prompt conditioning
#   in the backbone (AdaLN off, no prompt tokens): the prompt enters only the heads (FiLM), the cosine map and the
#   policy, so the canvas stays prompt-free as the distill target and the cosine map assume; reason:
#   canvit_claude/canvit/search/zeroshot_improve/picture_drop/README.md)
#   | cosmap-distill-centred (row 17 exp51e, c2, Jonathan 2026-12-09: = cosmap-distill with the picture rows' cosine
#   map centred (--cfg.prompt.cosine-centre visual: cos orthogonal to the mean DINOv3 patch direction) in training and
#   eval; picture (w_h, w_p, b_p) refitted on the centred map like the default (same script, basic-v5 training trials,
#   frozen exp38): 9.02 5.82 -2.15; text entries = the default. Conditioning kept as in C1 (centred map at eval on
#   C1 20k: heatmap with vs without conditioning .887 vs .890); record picture_drop/README.md)
#   | cosmap-distill-nocond-frozen (row 21, c4, Jonathan 2026-12-09: = cosmap-distill-nocond with the backbone FROZEN,
#   control for how much of exp51d's zero-shot gain needs backbone fine-tuning; a frozen backbone forces the prompt
#   encoder and scene head into the head group (LR 4e-4 instead of 1e-5, Jonathan's variant A); record
#   canvit_claude/canvit/search/zeroshot_improve/picture_drop/exp51d_frozen_plan.md)
#   | cosmap-distill-nocond-frozen-centred (row 21, c4, Jonathan 2026-12-09 19:0x: = cosmap-distill-nocond-frozen with
#   the picture rows' cosine map centred + the picture init refit, as cosmap-distill-centred; submit with
#   MAX_STEPS=40000; compared with exp51d-centred)
#   | class-cs18train (row 23, c4, Jonathan 2026-12-10 02:2x via canvit_manager: class-cued COCO-Search18 reference
#   for the zero-shot runs: = run 8 (cosmap-distill-nocond-frozen-centred) except conditioning + data: the 18-class
#   embedding (--cfg.prompt.cue class, no prompt/map/distill), trained on COCO-Search18 split1 train without the
#   pairs on valid pictures, random training lengths as run 8; run 8's resolved aug, n_timesteps 10 and eval policy pinned
#   (the CS18 dataset defaults differ: aug, 4 glimpses, random/greedy/policy);
#   val = split1 valid; submit with MAX_STEPS=10000 VAL_EVERY=1000; record
#   canvit_claude/canvit/search/zeroshot_improve/cs18_trained/plan.md)
#   | cosmap-policyonly-centred (row 21, c4, Jonathan 2026-12-09 19:0x: policy-only baseline: backbone AND heads frozen
#   (--spec.train-head False: prompt encoder, scene head and (w_h, w_p, b_p) stay at init too), no distill, no prompt
#   conditioning in the backbone, centred picture map + refit init; only the policy trains, so the heatmap and presence
#   stay the training-free baseline's (centred); submit with MAX_STEPS=40000)
#   | cosmap-centred (row 15, c3, Jonathan 2026-12-09: every arm re-run with the centred picture cosine, 40k steps:
#   = cosmap (no distill) + exp51e's centring and picture (w_h, w_p, b_p) refit; MAX_STEPS=40000 at submit)
#   | residual-distill-centred (row 15, c3, Jonathan 2026-12-09: exp51b-centred = residual-distill (fixed w_pi) + the
#   same centring, refit and picture w_pi as residual-learn-distill-centred, so the two differ only in learned vs fixed)
#   | residual-learn-distill-centred (row 15, c3, same request: = residual-learn-distill + exp51e's centring and refit;
#   picture w_pi init refitted on the centred map by exp51b's rule (softmax(w_pi * c) entropy 4.0 on picture-only
#   training trials; sweep 17875765, K x 9.02 for K 3-8: entropy 4.74/4.27/3.91/3.62/3.19 -> 42.7); record canvit_claude/canvit/search/zeroshot_improve/README.md 'Centred re-runs')
#   | cosmap-distill-nocond-centred (row 17 exp51d-centred, c2, Jonathan 2026-12-09 via canvit_manager: = exp51d
#   (cosmap-distill-nocond) + the centred picture cosine and picture init refit of exp51e; 40k steps)
#   | residual-learn-distill-nocond-centred (row 24, c3, Jonathan 2026-12-10 02:0x via canvit_manager: = exp51d-centred
#   (cosmap-distill-nocond-centred) + the residual policy with learned w_pi, init as residual-learn-distill-centred)
#   | exp52c-top-cos / exp52c-top-nocos (+ -presrew) / exp52c-presrew (row 27 exp52c, c4, Jonathan 2026-12-11 via
#   canvit_manager: = cosmap-distill-nocond-centred (run 7) + presence read at the final heatmap's top cell
#   (--cfg.presence-readout top_cos: Linear(h_top) + w_p c_top + b_p; top_nocos: Linear(h_top) only) and/or the
#   presence reward (-presrew: --rl.presence-reward add --rl.presence-reward-form logit); run name = ARM-v5-sSEED;
#   MAX_STEPS=40000; record canvit_claude/canvit/search/presence_zeroshot/)
#   | exp52a (row 28, c3, Jonathan 2026-12-11 via canvit_manager: = cosmap-distill-nocond-centred (run 7) on the
#   release basic-v6 = basic-v5 + scene-fitting hard negatives, sampler_defaults hard_absent_share 0.9 from its
#   meta.json; run name exp52a-v6-sSEED; MAX_STEPS=40000; record canvit_claude/get_datasets/basic-v6/)
#   | exp52a-adaln (row 43, c3, Jonathan 2026-12-19 via canvit_manager: = exp52a (run 7's recipe on basic-v6) with the
#   backbone conditioned through AdaLN only (--cfg.prompt.adaln, no prompt tokens); run name exp52a-adaln-v6-sSEED;
#   MAX_STEPS=40000; record canvit_claude/canvit/search/adaln_only_v6/)
# Submit: [ARM=...] SEED=1 TRAIN_COMMIT=<sha> [QOS=2h] bash slurm/runs/exp51_cosine_map/exp51.sh
# PRINT_ARGS=1 SEED=1 bash ... -> print EXTRA_ARGS and exit (the smoke runs these, plus its overrides)
set -euo pipefail
SEED="${SEED:?SEED}"
ARM="${ARM:-cosmap}"
RUN_GROUP=jon_exp51_cosine_map
RUN_NAME=exp51-$ARM-v5-s$SEED
# Final runs (Jonathan 2026-12-09 19:4x, canvit_manager): every centred arm is a final run and gets the fixed tag
# "final" -> a fresh run dir + W&B id (never resumes an earlier centred dir, e.g. the stopped exp51e at step 8000
# with init 9.02); the cosine init itself is in the config ($CENTRED). Plain arms keep their names (their runs exist).
case $ARM in *-centred) RUN_NAME=exp51-$ARM-final-v5-s$SEED ;; esac
case $ARM in class-cs18train) RUN_NAME=exp51-$ARM-s$SEED ;; esac
case $ARM in exp52c-*) RUN_NAME=$ARM-v5-s$SEED ;; esac
case $ARM in exp52a) RUN_NAME=exp52a-v6-s$SEED ;; esac
# exp52a-<twin arm> (row 28, Jonathan 2026-12-11 ~19:2x via canvit_manager): the twin arm's recipe 1:1 on basic-v6
# (release_dir is the only config change; the hard share comes from basic-v6's meta.json). Twins (Jonathan's set, run 7's
# exp52c variants): exp52c-top-cos (A0), exp52c-top-cos-presrew (A1), exp52c-presrew (R). Run name exp52a-<twin>-v6-sSEED.
# <arm>-ef (row 49, c3, Jonathan 2026-12-27 via canvit_manager: early freeze): the arm's recipe, started from the
# weights + policy of FREEZE_FROM (an earlier run's checkpoint, e.g. its select.pt at step 8000; --cfg.seed-ckpt, fresh
# AdamW, step 0) with backbone, heads, prompt encoder and scene head frozen: only the policy trains. Keeps every
# validated step-*.pt. Run name <arm's name>-ef<FREEZE_TAG>. Record canvit_claude/canvit/search/early_freeze/README.md.
EF=""
case $ARM in *-ef) EF=1; ARM=${ARM%-ef}; RUN_NAME=exp51-$ARM-v5-s$SEED
  case $ARM in exp52a|exp52a-*) ;; *) echo "REFUSING: -ef only for the exp52a (basic-v6) arms, run names of others not derived"; exit 1 ;; esac
  FREEZE_FROM="${FREEZE_FROM:?FREEZE_FROM=<checkpoint to start from>}"; FREEZE_TAG="${FREEZE_TAG:?FREEZE_TAG=<name, e.g. 8k>}"
  [ -f "$FREEZE_FROM" ] || { echo "REFUSING: $FREEZE_FROM missing"; exit 1; } ;; esac
# <arm>-hist (row 50, c3, Jonathan 2026-12-29 via canvit_manager): the arm's recipe + past-fixation maps as an extra policy
# input (--rl.history); with INIT_GAZE=<gaze best.pt> the policy starts from that MIT1003 gaze head (--cfg.init-policy-gaze,
# cue inputs zero / identity, so step 0 = the human model). Run name <arm's name>-hist[-gazeinit]. Record
# canvit_claude/canvit/search/human_pretrained_policy/plan.md.
HIST=""
case $ARM in *-hist) HIST=1; ARM=${ARM%-hist}
  case $ARM in exp52a|exp52a-*) ;; *) echo "REFUSING: -hist only for the exp52a (basic-v6) arms"; exit 1 ;; esac
  [ -z "${INIT_GAZE:-}" ] || [ -f "$INIT_GAZE" ] || { echo "REFUSING: $INIT_GAZE missing"; exit 1; } ;; esac
# KL_GAZE=<beta> (row 51, c3, 2027-01-02 via canvit_manager): with -hist + INIT_GAZE, the policy loss gets
# beta * KL(gaze head || policy) to a frozen copy of the loaded head (--cfg.policy-kl-gaze). Run name + -kl<beta>.
if [ -n "${KL_GAZE:-}" ] && { [ -z "$HIST" ] || [ -z "${INIT_GAZE:-}" ]; }; then echo "REFUSING: KL_GAZE needs an -hist arm with INIT_GAZE"; exit 1; fi
case $ARM in exp52a) RUN_NAME=exp52a-v6-s$SEED ;; esac
V6=""
case $ARM in exp52a-*) V6=1; RUN_NAME=$ARM-v6-s$SEED; ARM=${ARM#exp52a-} ;; esac
[ -n "$EF" ] && RUN_NAME=$RUN_NAME-ef$FREEZE_TAG
[ -n "$HIST" ] && RUN_NAME=$RUN_NAME-hist${INIT_GAZE:+-gazeinit}
[ -n "${KL_GAZE:-}" ] && RUN_NAME=$RUN_NAME-kl$KL_GAZE
LR=0.0004
MAX_STEPS="${MAX_STEPS:-20000}"
STEPS_PER_JOB="${STEPS_PER_JOB:-4000}"
N_JOBS=$(( (MAX_STEPS + STEPS_PER_JOB - 1) / STEPS_PER_JOB ))
ARRAY="${ARRAY:-0-${N_JOBS}%1}"          # one spare task: resumes after a time limit, else exits at once
TIME="${TIME:-01:55:00}"                # exp48-v5-vmix: 0.79 s/step, tasks of 4000 in 1:50 (+ the CS18 val here)
MEM="${MEM:-64G}"
NGPU=1
TASK=search
CKPT=/mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit/logs/jon_exp38_multi_retina/exp38-multi-retina-4gpu-lr2x-s1-decay0.1x-from360k/checkpoints/step-442368.pt
RELEASE=/mnt/vast-nhr/projects/nib00021/jonathan/datasets/visual_search/search_release/basic-v5
case $ARM in exp52a) RELEASE=${RELEASE%/basic-v5}/basic-v6 ;; esac
[ -n "$V6" ] && RELEASE=${RELEASE%/basic-v5}/basic-v6  # exp52a-<twin>
[ -f "$CKPT" ] || { echo "REFUSING: $CKPT missing"; exit 1; }
[ -f "$RELEASE/meta.json" ] || { echo "REFUSING: $RELEASE missing"; exit 1; }
# exp48.sh COMMON + v5-vmix's ARM_ARGS, 1:1
COMMON="--cfg.dataset release --cfg.release-dir $RELEASE --cfg.prompt.cue prompt
 --cfg.model-repo $CKPT --cfg.retina cmf0.75_res65_cps6 --cfg.seed $SEED
 --cfg.batch-size 32 --cfg.eval-batch-size 32 --cfg.num-workers 12
 --cfg.max-steps $MAX_STEPS --cfg.val-every 4000 --cfg.viz-every 2000 --cfg.log-every 20
 --cfg.peak-lr $LR --cfg.weight-decay 0.0001 --cfg.warmup-steps 0 --cfg.lr-schedule constant --cfg.supervise every
 --cfg.head-block-layers 3 --cfg.head-levels 3 --cfg.wandb-project $RUN_GROUP
 --rl.block-layers 3 --rl.policy-levels 3 --rl.reward fractional --rl.reward-center running_mean
 --rl.reward-scale running_std --rl.policy-lr $LR --rl.policy-weight-decay 0.0001 --rl.policy-betas 0.9 0.999
 --rl.policy-warmup-steps 0 --rl.policy-warmup-frac 0
 --rl.objective pg --rl.entropy-target 4.0 --rl.entropy-alpha-min 1e-6 --rl.entropy-alpha-max None
 --rl.entropy-alpha-init None --rl.entropy-update per_rollout --rl.alpha-lr 0.01
 --opts.n-steps $STEPS_PER_JOB --opts.resume True --opts.amp-dtype bfloat16
 --cfg.prompt.tokens 2x2 --cfg.prompt.backbone-lr 1e-5 --cfg.prompt.optim-group backbone --cfg.prompt.visual-share 0.5"
ARM_ARGS="--cfg.prompt.cosine-map --cfg.prompt.scene-optim-group backbone --cfg.prompt.eval-cosine-baseline"
# Every centred arm takes the picture-centring flags + cosine init from here (one place; canvit_manager 2026-12-09)
# Picture (w_h, w_p, b_p) = (18, 10, -3.57), c2 row 17 sweep 2026-12-09: the init fitted on the centred map (9.02 5.82
# -2.15, basic-v5 training trials) gives the map too little weight out of domain and training does not move it
# (9.02 -> 8.94 in 8k steps). Eval-only sweep on exp51e 8k + exp51d 20k: w_h 18 = smallest value within noise of the
# best on CS18 picture found_cell t9 and better, not worse, in domain; w_p 10 (CS18 presence AUC rises monotonically
# with w_p, in-domain AUC falls slightly; 10 takes most of the gain at -.002 in domain); b_p refitted for w_p 10 on the
# same training trials (w_p fixed, BCE). Text entries unchanged. Record:
# canvit_claude/canvit/search/zeroshot_improve/picture_drop/README.md (w_h sweep).
CENTRED="--cfg.prompt.cosine-centre visual --cfg.prompt.cosine-init 17.9 12.47 -2.65 18 10 -3.57"
case $ARM in
  cosmap) ;;
  cosmap-distill) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0" ;;
  residual-distill) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.policy-residual 100.3 58.3 --rl.entropy-target ${ENT:-4.0}" ;;
  residual-learn-distill) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.policy-residual 100.3 58.3 --cfg.prompt.policy-residual-learn --rl.entropy-target ${ENT:-4.0}" ;;
  cosmap-distill-nocond) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.no-adaln --cfg.prompt.tokens none" ;;
  cosmap-distill-nocond-frozen) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.no-adaln --cfg.prompt.tokens none --spec.train-backbone False --spec.task-grad-to-backbone False --cfg.prompt.optim-group head --cfg.prompt.scene-optim-group head" ;;
  cosmap-distill-nocond-centred) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.no-adaln --cfg.prompt.tokens none $CENTRED" ;;
  cosmap-distill-nocond-frozen-centred) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.no-adaln --cfg.prompt.tokens none --spec.train-backbone False --spec.task-grad-to-backbone False --cfg.prompt.optim-group head --cfg.prompt.scene-optim-group head $CENTRED" ;;
  class-cs18train) COMMON="${COMMON/--cfg.dataset release --cfg.release-dir $RELEASE --cfg.prompt.cue prompt/--cfg.dataset coco_search18 --cfg.prompt.cue class}"
    COMMON="${COMMON/--cfg.prompt.tokens 2x2 --cfg.prompt.backbone-lr 1e-5 --cfg.prompt.optim-group backbone --cfg.prompt.visual-share 0.5/}"
    COMMON="${COMMON/--cfg.val-every 4000/--cfg.val-every ${VAL_EVERY:-1000}}"
    ARM_ARGS="--cfg.coco-drop-valid-pictures --cfg.class-random-train-length --cfg.n-timesteps 10 --cfg.eval-policies policy --cfg.aug.crop-scale 0.9 1.0 --cfg.aug.color-jitter True --cfg.aug.jitter 0.4 0.4 0.4 0.0 --cfg.aug.grayscale-p 0.0" ;;
  cosmap-policyonly-centred) ARM_ARGS="$ARM_ARGS --cfg.prompt.no-adaln --cfg.prompt.tokens none --spec.train-backbone False --spec.task-grad-to-backbone False --cfg.prompt.optim-group head --cfg.prompt.scene-optim-group head --spec.train-head False $CENTRED" ;;
  cosmap-distill-centred) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 $CENTRED" ;;
  cosmap-centred) ARM_ARGS="$ARM_ARGS $CENTRED" ;;
  residual-distill-centred) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 $CENTRED --cfg.prompt.policy-residual 100.3 42.7 --rl.entropy-target ${ENT:-4.0}" ;;
  residual-learn-distill-centred) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 $CENTRED --cfg.prompt.policy-residual 100.3 42.7 --cfg.prompt.policy-residual-learn --rl.entropy-target ${ENT:-4.0}" ;;
  residual-learn-distill-nocond-centred) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.no-adaln --cfg.prompt.tokens none $CENTRED --cfg.prompt.policy-residual 100.3 42.7 --cfg.prompt.policy-residual-learn --rl.entropy-target ${ENT:-4.0}" ;;
  exp52c-top-cos) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.no-adaln --cfg.prompt.tokens none $CENTRED --cfg.presence-readout top_cos" ;;
  exp52c-top-nocos) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.no-adaln --cfg.prompt.tokens none $CENTRED --cfg.presence-readout top_nocos" ;;
  exp52c-top-cos-presrew) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.no-adaln --cfg.prompt.tokens none $CENTRED --cfg.presence-readout top_cos --rl.presence-reward add --rl.presence-reward-form logit" ;;
  exp52c-top-nocos-presrew) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.no-adaln --cfg.prompt.tokens none $CENTRED --cfg.presence-readout top_nocos --rl.presence-reward add --rl.presence-reward-form logit" ;;
  exp52a) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.no-adaln --cfg.prompt.tokens none $CENTRED" ;;
  adaln) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.adaln --cfg.prompt.tokens none $CENTRED" ;;
  exp52c-presrew) ARM_ARGS="$ARM_ARGS --cfg.prompt.distill-weight 1.0 --cfg.prompt.no-adaln --cfg.prompt.tokens none $CENTRED --rl.presence-reward add --rl.presence-reward-form logit" ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
# c2's human eval per prompt type (canvit_manager 2026-12-08; logging only, val/human/{text,visual}/*), at the val steps
HUMANLIKE_ARGS="${HUMANLIKE_ARGS---opts.human-eval-every 4000 --opts.human-eval-data /mnt/vast-nhr/projects/nib00021/jonathan/datasets/human_scanpaths/online_eval/cs18_fitscore_tp_100x5_s0.pt}"
# Row 33 (Jonathan 2026-12-14): CS18_VAL_PART=select -> the in-training COCO-Search18 val on the selection set of split1
# train (keys cs18sel/; checkpoint + presence threshold are chosen there, valid / extended are scored on final checkpoints
# only). Unset: split1 valid as before (keys cs18/), args unchanged.
[ -n "${CS18_VAL_PART:-}" ] && ARM_ARGS="$ARM_ARGS --cfg.cs18-val-part $CS18_VAL_PART"
# -ef: frozen as the policy-only arm (cosmap-policyonly-centred), from FREEZE_FROM's weights; tyro takes the last flag
[ -n "$EF" ] && ARM_ARGS="$ARM_ARGS --spec.train-backbone False --spec.task-grad-to-backbone False --spec.train-head False --cfg.prompt.optim-group head --cfg.prompt.scene-optim-group head --cfg.seed-ckpt $FREEZE_FROM --opts.keep-ckpts 0"
[ -n "$HIST" ] && ARM_ARGS="$ARM_ARGS --rl.history${INIT_GAZE:+ --cfg.init-policy-gaze $INIT_GAZE} --opts.keep-ckpts 0"
[ -n "${KL_GAZE:-}" ] && ARM_ARGS="$ARM_ARGS --cfg.policy-kl-gaze $KL_GAZE"
EXTRA_ARGS="$(echo $COMMON) $ARM_ARGS $HUMANLIKE_ARGS"
[ -n "${PRINT_ARGS:-}" ] && { echo "$EXTRA_ARGS"; exit 0; }
TRAIN_COMMIT="${TRAIN_COMMIT:?TRAIN_COMMIT=<canvit main commit with --cfg.prompt.cosine-map>}"
cd /mnt/vast-nhr/projects/nib00021/jonathan/repos/canvit
mkdir -p "logs/$RUN_GROUP/$RUN_NAME/log"
export TASK RUN_GROUP RUN_NAME NGPU EXTRA_ARGS TRAIN_COMMIT HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
sbatch \
    ${PARTITION:+--partition=$PARTITION} \
    --gpus-per-node=${GPU:-A100}:$NGPU \
    --ntasks-per-node=$NGPU \
    ${QOS:+--qos=$QOS} \
    ${EXCLUDE:+--exclude=$EXCLUDE} \
    --mem=$MEM \
    --time=$TIME \
    --array="$ARRAY" \
    --output="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" \
    --error="logs/$RUN_GROUP/$RUN_NAME/log/job-%A_%a.log" \
    --export=ALL \
    slurm/harness_train.sbatch

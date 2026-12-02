#!/usr/bin/env bash
set -euo pipefail
REAL='/root/blockdata/SparseRoute-WAM-Paper/lebero realrobot'
PY='/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11'
BASE='/root/blockdata/SparseRoute-WAM-Paper/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt'
RUN="$REAL/training/tape_in_three_episodes_20260919_v1"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1
cd "$REAL/training"
"$PY" -m unittest test_tape_episodes test_multitask_wam -q
mkdir "$RUN"
tar --keep-old-files -xf "$REAL/tape_new_20260919.tar" -C "$REAL/data"
"$PY" multitask_data.py --manifest tape_in_manifest.json --data-root "$REAL/data" --base "$BASE" --output "$RUN/real_cache.pt"
# The clean holdout model never loads weights previously adapted on any real demo.
"$PY" train_tape_episodes.py --cache "$RUN/real_cache.pt" --base "$BASE" --output "$RUN/episode_holdout" --holdout trajectory_20260919_165406 --steps 4000 > "$RUN/episode_holdout.log" 2>&1 &
HOLDOUT_PID=$!
# Separate full-fit candidate uses all three demos; its scores are explicitly training scores.
"$PY" train_tape_episodes.py --cache "$RUN/real_cache.pt" --base "$BASE" --output "$RUN/full_fit" --resume "$REAL/training/multitask_imagination_20260919_v1/self_trained_s0/best.pt" --steps 8000 --lr 0.00015 > "$RUN/full_fit.log" 2>&1 &
FULL_PID=$!
RESULT=0
wait "$HOLDOUT_PID" || RESULT=1
wait "$FULL_PID" || RESULT=1
if [ "$RESULT" -ne 0 ]; then exit "$RESULT"; fi
"$PY" verify_tape_raw.py --cache "$RUN/real_cache.pt" --checkpoint "$RUN/full_fit/best.pt" --data-root "$REAL/data" --output "$RUN/raw_inference_verification.json"
echo TAPE_TRAINING_AND_OFFLINE_VERIFICATION_COMPLETE

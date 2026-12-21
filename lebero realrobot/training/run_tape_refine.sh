#!/usr/bin/env bash
set -euo pipefail
REAL='/root/blockdata/SparseRoute-WAM-Paper/lebero realrobot'
PY='/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11'
BASE='/root/blockdata/SparseRoute-WAM-Paper/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt'
RUN="$REAL/training/tape_in_three_episodes_20260919_v1"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1
cd "$REAL/training"
test -f "$RUN/raw_inference_verification.json"
"$PY" train_tape_episodes.py --cache "$RUN/real_cache.pt" --base "$BASE" --output "$RUN/full_fit_refined" --resume "$RUN/full_fit/best.pt" --steps 6000 --lr 0.00005 > "$RUN/full_fit_refined.log" 2>&1
"$PY" verify_tape_raw.py --cache "$RUN/real_cache.pt" --checkpoint "$RUN/full_fit_refined/best.pt" --data-root "$REAL/data" --output "$RUN/refined_raw_inference_verification.json"
"$PY" audit_tape_errors.py --cache "$RUN/real_cache.pt" --checkpoint "$RUN/full_fit_refined/best.pt" --output "$RUN/refined_error_audit.json"
echo TAPE_REFINEMENT_COMPLETE

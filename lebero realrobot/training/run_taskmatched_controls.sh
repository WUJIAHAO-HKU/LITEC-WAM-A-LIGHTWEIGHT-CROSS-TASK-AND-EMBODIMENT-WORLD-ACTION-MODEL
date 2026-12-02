#!/usr/bin/env bash
set -euo pipefail
REAL='/root/blockdata/SparseRoute-WAM-Paper/lebero realrobot'
PY='/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11'
BASE='/root/blockdata/SparseRoute-WAM-Paper/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt'
RUN="$REAL/training/multitask_imagination_20260919_v1"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1
cd "$REAL/training"
test -f "$RUN/synthetic/report.json"
for SEED in 0 1 2; do
  "$PY" train_multitask.py --cache "$RUN/real_cache.pt" --base "$BASE" --resume "$RUN/teacher_s$SEED/best.pt" --matched-real "$RUN/synthetic/synthetic.pt" --output "$RUN/task_matched_real_s$SEED" --seed "$SEED" --steps 3000 --eval-every 500 --lr 0.0001 > "$RUN/task_matched_real_s$SEED.log" 2>&1
done
touch "$RUN/task_matched_controls.done"
echo 'TASK_MATCHED_CONTROLS_COMPLETE'

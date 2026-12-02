#!/usr/bin/env bash
set -euo pipefail
REAL='/root/blockdata/SparseRoute-WAM-Paper/lebero realrobot'
PY='/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11'
BASE='/root/blockdata/SparseRoute-WAM-Paper/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt'
RUN="$REAL/training/multitask_imagination_20260919_v1"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1
cd "$REAL/training"
# Bounded wait for our own finite upstream training stage. Does not touch other jobs.
for ATTEMPT in $(seq 1 360); do
  if [ -f "$RUN/renderer/completed.json" ]; then break; fi
  sleep 5
done
test -f "$RUN/renderer/completed.json"
"$PY" generate_imagination.py --run "$RUN" --output "$RUN/synthetic" --attempts 24 --max-chunks 3 > "$RUN/generation.log" 2>&1
for SEED in 0 1 2; do
  "$PY" train_multitask.py --cache "$RUN/real_cache.pt" --base "$BASE" --resume "$RUN/teacher_s$SEED/best.pt" --output "$RUN/real_continued_s$SEED" --seed "$SEED" --steps 3000 --eval-every 500 --lr 0.0001 > "$RUN/real_continued_s$SEED.log" 2>&1
  if "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["training_windows"]>0 else 1)' "$RUN/synthetic/report.json"; then
    "$PY" train_multitask.py --cache "$RUN/real_cache.pt" --base "$BASE" --resume "$RUN/teacher_s$SEED/best.pt" --synthetic "$RUN/synthetic/synthetic.pt" --output "$RUN/self_trained_s$SEED" --seed "$SEED" --steps 3000 --eval-every 500 --lr 0.0001 > "$RUN/self_trained_s$SEED.log" 2>&1
  else
    echo 'SELF_TRAINING_SKIPPED: no generated samples passed quality gates'
  fi
done
"$PY" evaluate_multitask_experiment.py --run "$RUN" > "$RUN/final_evaluation.log" 2>&1
echo 'STAGE2_COMPLETE'

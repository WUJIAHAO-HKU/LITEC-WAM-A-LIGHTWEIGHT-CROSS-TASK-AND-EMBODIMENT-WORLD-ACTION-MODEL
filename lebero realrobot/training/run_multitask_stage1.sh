#!/usr/bin/env bash
set -euo pipefail
REAL='/root/blockdata/SparseRoute-WAM-Paper/lebero realrobot'
PY='/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11'
BASE='/root/blockdata/SparseRoute-WAM-Paper/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt'
RUN="$REAL/training/multitask_imagination_20260919_v1"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1
cd "$REAL/training"
"$PY" -m unittest test_multitask_wam -q
if [ ! -d "$REAL/data/trajectory_20260918_180032" ]; then
  tar --keep-old-files -xf "$REAL/tape_demos_20260919.tar" -C "$REAL/data"
fi
mkdir "$RUN"
"$PY" multitask_data.py --manifest multitask_manifest.json --data-root "$REAL/data" --base "$BASE" --output "$RUN/real_cache.pt"
for SEED in 0 1 2; do
  "$PY" train_multitask.py --cache "$RUN/real_cache.pt" --base "$BASE" --output "$RUN/teacher_s$SEED" --seed "$SEED" --steps 6000 --eval-every 1000 > "$RUN/teacher_s$SEED.log" 2>&1
done
"$PY" train_view_decoder.py --cache "$RUN/real_cache.pt" --output "$RUN/renderer" --steps 1800 > "$RUN/renderer.log" 2>&1
echo 'STAGE1_COMPLETE'

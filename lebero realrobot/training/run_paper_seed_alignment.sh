#!/usr/bin/env bash
set -euo pipefail
REAL='/root/blockdata/SparseRoute-WAM-Paper/lebero realrobot'
PY='/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11'
cd "$REAL/training"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1
exec "$PY" train_paper_joint_refinement.py \
 --cache multitask_imagination_20260919_v1/real_cache.pt \
 --checkpoint paper_temporal_refinement_20260922_v1/best.pt \
 --decoder multitask_imagination_20260919_v1/renderer/best.pt \
 --output paper_seed_alignment_20260922_v1 \
 --steps 8000 --batch 24 --eval-every 1000 \
 --spatial-decoder --temporal-feedback --resume-auxiliary --seed-alignment --skip-test

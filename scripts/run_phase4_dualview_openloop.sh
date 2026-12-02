#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
export PYTHONPATH="$ROOT/src"

"$PY" "$ROOT/scripts/evaluate_libero_open_loop.py" \
  --manifest "$MANIFEST" \
  --checkpoint "$ROOT/results/phase4_dualview_sparse_5000_seed20260829/model_final.pt" \
  --output "$ROOT/results/phase4_dualview_sparse_5000_seed20260829/openloop_test512.json" \
  --split test --max-windows 512 --batch-size 8 --flow-steps 8 \
  --seed 20260830 --memory-cap-gib 50 &
sparse_pid=$!

"$PY" "$ROOT/scripts/evaluate_libero_open_loop.py" \
  --manifest "$MANIFEST" \
  --checkpoint "$ROOT/results/phase4_dualview_dense_5000_seed20260829/model_final.pt" \
  --output "$ROOT/results/phase4_dualview_dense_5000_seed20260829/openloop_test512.json" \
  --split test --max-windows 512 --batch-size 8 --flow-steps 8 \
  --seed 20260830 --memory-cap-gib 50 &
dense_pid=$!

wait "$sparse_pid"
wait "$dense_pid"

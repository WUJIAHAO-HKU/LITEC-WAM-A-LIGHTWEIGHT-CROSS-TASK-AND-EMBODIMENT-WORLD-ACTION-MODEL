#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
SPARSE="$ROOT/results/phase4_dualview_sparse_5000_seed20260829"
DENSE="$ROOT/results/phase4_dualview_dense_5000_seed20260829"
export PYTHONPATH="$ROOT/src"
mkdir -p "$SPARSE" "$DENSE"

"$PY" "$ROOT/scripts/train_libero_short.py" \
  --manifest "$MANIFEST" --output-dir "$SPARSE" \
  --steps 5000 --batch-size 4 --workers 2 --hidden 992 \
  --experts 8 --top-k 2 --learning-rate 1e-4 --seed 20260829 \
  --memory-cap-gib 50 --router-supervision-weight 0.02 \
  --phase-class-weighting inverse_sqrt --language-mode tokens --use-wrist \
  --mode joint >"$SPARSE/train.log" 2>&1 &
sparse_pid=$!

"$PY" "$ROOT/scripts/train_libero_short.py" \
  --manifest "$MANIFEST" --output-dir "$DENSE" \
  --steps 5000 --batch-size 4 --workers 2 --hidden 992 \
  --experts 1 --top-k 1 --learning-rate 1e-4 --seed 20260829 \
  --memory-cap-gib 50 --language-mode tokens --use-wrist \
  --mode joint >"$DENSE/train.log" 2>&1 &
dense_pid=$!

set +e
wait "$sparse_pid"
sparse_rc=$?
wait "$dense_pid"
dense_rc=$?
set -e
echo "TRAIN_RC $sparse_rc $dense_rc"
test "$sparse_rc" -eq 0
test "$dense_rc" -eq 0

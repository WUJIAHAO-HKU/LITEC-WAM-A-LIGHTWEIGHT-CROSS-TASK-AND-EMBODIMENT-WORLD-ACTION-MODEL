#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
OUT="$ROOT/results/phase4_formal_dualview_dense_100k_windows_seed20260829"
export PYTHONPATH="$ROOT/src"
mkdir -p "$OUT"

(
  "$PY" "$ROOT/scripts/train_libero_short.py" \
    --manifest "$ROOT/manifests/libero_spatial_object_v3_phase_language.json" \
    --output-dir "$OUT" --steps 12500 --batch-size 8 --workers 2 \
    --hidden 992 --experts 1 --top-k 1 --capacity-factor 3 \
    --learning-rate 1e-4 --warmup-steps 500 --min-lr-ratio 0.1 \
    --seed 20260829 --memory-cap-gib 50 --language-mode tokens --use-wrist \
    --mode joint >"$OUT/train.log" 2>&1
  "$PY" "$ROOT/scripts/evaluate_libero_open_loop.py" \
    --manifest "$ROOT/manifests/libero_spatial_object_v3_phase_language.json" \
    --checkpoint "$OUT/model_final.pt" --output "$OUT/openloop_test512.json" \
    --split test --max-windows 512 --batch-size 8 --flow-steps 8 \
    --seed 20260830 --memory-cap-gib 50
) &
dense_pid=$!

"$ROOT/scripts/run_phase3_suite_pilot.sh" \
  "$ROOT/results/phase4_formal_dualview_sparse_100k_windows_seed20260829/model_final.pt" \
  phase4_formal_dualview_sparse_spatial_n3_pilot 12740 \
  sparse-token-phase-dualview-100k libero_spatial true &
spatial_pid=$!

set +e
wait "$dense_pid"
dense_rc=$?
wait "$spatial_pid"
spatial_rc=$?
set -e
echo "PARALLEL_RC $dense_rc $spatial_rc"
test "$dense_rc" -eq 0
test "$spatial_rc" -eq 0

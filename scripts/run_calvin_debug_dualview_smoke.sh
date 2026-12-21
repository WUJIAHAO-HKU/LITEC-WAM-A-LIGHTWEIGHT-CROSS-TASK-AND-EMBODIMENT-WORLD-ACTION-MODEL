#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/calvin_debug_v1.json"
export PYTHONPATH="$ROOT/src"

run_one() {
  local kind="$1" experts="$2" top_k="$3" router="$4" weighting="$5"
  local out="$ROOT/results/calvin_debug_dualview_${kind}_500_seed20260829"
  mkdir -p "$out"
  "$PY" "$ROOT/scripts/train_libero_short.py" --dataset-kind calvin \
    --manifest "$MANIFEST" --output-dir "$out" --steps 500 --batch-size 4 \
    --workers 2 --hidden 992 --experts "$experts" --top-k "$top_k" \
    --learning-rate 1e-4 --seed 20260829 --memory-cap-gib 50 \
    --router-supervision-weight "$router" --phase-class-weighting "$weighting" \
    --language-mode tokens --use-wrist --mode joint >"$out/train.log" 2>&1
  "$PY" "$ROOT/scripts/evaluate_libero_open_loop.py" --dataset-kind calvin \
    --manifest "$MANIFEST" --checkpoint "$out/model_final.pt" \
    --output "$out/openloop_test.json" --split test --max-windows 43 \
    --batch-size 4 --flow-steps 8 --seed 20260830 --memory-cap-gib 50
}

run_one sparse 8 2 0.02 inverse_sqrt & p1=$!
run_one dense 1 1 0.0 none & p2=$!
wait "$p1"
wait "$p2"

#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
export PYTHONPATH="$ROOT/src"

run_one() {
  local variant="$1" hidden="$2" seed="$3"
  local out="$ROOT/results/phase6_formal_dualview_sparse_${variant}_h${hidden}_100k_windows_seed${seed}"
  mkdir -p "$out"
  if ! test -s "$out/result.json" || ! test -s "$out/model_final.pt"; then
    "$PY" "$ROOT/scripts/train_libero_short.py" \
      --manifest "$MANIFEST" --output-dir "$out" --steps 12500 --batch-size 8 \
      --workers 2 --hidden "$hidden" --experts 8 --top-k 2 --capacity-factor 3 \
      --learning-rate 1e-4 --warmup-steps 500 --min-lr-ratio 0.1 \
      --seed "$seed" --memory-cap-gib 50 --router-supervision-weight 0.02 \
      --phase-class-weighting inverse_sqrt --language-mode tokens --use-wrist \
      --mode joint >"$out/train.log" 2>&1
  fi
  if ! test -s "$out/openloop_test512.json"; then
    "$PY" "$ROOT/scripts/evaluate_libero_open_loop.py" \
      --manifest "$MANIFEST" --checkpoint "$out/model_final.pt" \
      --output "$out/openloop_test512.json" --split test --max-windows 512 \
      --batch-size 8 --flow-steps 8 --seed 20260830 --memory-cap-gib 50
  fi
}

pids=()
for seed in 20260829 20260830 20260831 20260832 20260833 20260834; do
  run_one total_matched 776 "$seed" & pids+=("$!")
  run_one active_matched 952 "$seed" & pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
exit "$failed"

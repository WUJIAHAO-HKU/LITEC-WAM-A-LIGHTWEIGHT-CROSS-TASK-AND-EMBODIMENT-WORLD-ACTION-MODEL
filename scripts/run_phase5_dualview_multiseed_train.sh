#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
export PYTHONPATH="$ROOT/src"

train_one() {
  local kind="$1"
  local seed="$2"
  local experts top_k router_weight phase_weighting
  if [ "$kind" = sparse ]; then
    experts=8; top_k=2; router_weight=0.02; phase_weighting=inverse_sqrt
  else
    experts=1; top_k=1; router_weight=0.0; phase_weighting=none
  fi
  local out="$ROOT/results/phase5_formal_dualview_${kind}_100k_windows_seed${seed}"
  mkdir -p "$out"
  "$PY" "$ROOT/scripts/train_libero_short.py" \
    --manifest "$MANIFEST" --output-dir "$out" \
    --steps 12500 --batch-size 8 --workers 2 --hidden 992 \
    --experts "$experts" --top-k "$top_k" --capacity-factor 3 \
    --learning-rate 1e-4 --warmup-steps 500 --min-lr-ratio 0.1 \
    --seed "$seed" --memory-cap-gib 50 \
    --router-supervision-weight "$router_weight" \
    --phase-class-weighting "$phase_weighting" \
    --language-mode tokens --use-wrist --mode joint >"$out/train.log" 2>&1
  "$PY" "$ROOT/scripts/evaluate_libero_open_loop.py" \
    --manifest "$MANIFEST" --checkpoint "$out/model_final.pt" \
    --output "$out/openloop_test512.json" --split test --max-windows 512 \
    --batch-size 8 --flow-steps 8 --seed 20260830 --memory-cap-gib 50
}

pids=()
for seed in 20260830 20260831; do
  train_one sparse "$seed" & pids+=("$!")
  train_one dense "$seed" & pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
exit "$failed"

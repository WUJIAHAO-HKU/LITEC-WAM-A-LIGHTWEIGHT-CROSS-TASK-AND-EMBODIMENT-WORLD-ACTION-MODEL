#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
export PYTHONPATH="$ROOT/src"

run_one() {
  local weight="$1" seed="$2" tag
  tag="${weight/./p}"
  local out="$ROOT/results/phase9_four_suite_action_route_w${tag}_h776_seed${seed}"
  mkdir -p "$out"
  "$PY" "$ROOT/scripts/train_libero_short.py" \
    --manifest "$MANIFEST" --output-dir "$out" \
    --steps 25000 --batch-size 8 --workers 1 \
    --hidden 776 --experts 8 --top-k 2 --capacity-factor 3 \
    --learning-rate 1e-4 --warmup-steps 1000 --min-lr-ratio 0.1 \
    --seed "$seed" --memory-cap-gib 50 \
    --router-supervision-weight "$weight" --phase-class-weighting inverse_sqrt \
    --action-route-conditioning --language-mode tokens --use-wrist --mode joint \
    >"$out/train.log" 2>&1
  "$PY" "$ROOT/scripts/evaluate_libero_open_loop.py" \
    --manifest "$MANIFEST" --checkpoint "$out/model_final.pt" \
    --output "$out/openloop_test512.json" --split test --max-windows 512 \
    --batch-size 8 --flow-steps 8 --seed 20260830 --memory-cap-gib 50
}

pids=()
for seed in 20260834 20260835 20260836 20260837; do
  run_one 0.02 "$seed" & pids+=("$!")
  run_one 0.05 "$seed" & pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
exit "$failed"

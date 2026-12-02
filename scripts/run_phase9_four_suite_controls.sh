#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
export PYTHONPATH="$ROOT/src"

run_one() {
  local variant="$1" hidden="$2" seed="$3" route_flag=()
  if [[ "$variant" == "action_route" ]]; then route_flag=(--action-route-conditioning); fi
  local out="$ROOT/results/phase9_four_suite_${variant}_w0p02_h${hidden}_seed${seed}"
  mkdir -p "$out"
  "$PY" "$ROOT/scripts/train_libero_short.py" \
    --manifest "$MANIFEST" --output-dir "$out" \
    --steps 25000 --batch-size 8 --workers 0 \
    --hidden "$hidden" --experts 8 --top-k 2 --capacity-factor 3 \
    --learning-rate 1e-4 --warmup-steps 1000 --min-lr-ratio 0.1 \
    --seed "$seed" --memory-cap-gib 50 \
    --router-supervision-weight 0.02 --phase-class-weighting inverse_sqrt \
    "${route_flag[@]}" --language-mode tokens --use-wrist --mode joint \
    >"$out/train.log" 2>&1
  "$PY" "$ROOT/scripts/evaluate_libero_open_loop.py" \
    --manifest "$MANIFEST" --checkpoint "$out/model_final.pt" \
    --output "$out/openloop_test512.json" --split test --max-windows 512 \
    --batch-size 8 --flow-steps 8 --seed 20260830 --memory-cap-gib 50
}

pids=()
for seed in 20260834 20260835 20260836 20260837; do
  run_one baseline 776 "$seed" & pids+=("$!")
  run_one action_route 952 "$seed" & pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
exit "$failed"

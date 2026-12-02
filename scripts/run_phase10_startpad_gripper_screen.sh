#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
export PYTHONPATH="$ROOT/src"

run_one() {
  local weight="$1"
  local tag="${weight/./p}"
  local out="$ROOT/results/phase10_startpad4_gripper_w${tag}_route0p02_h776_seed20260834"
  mkdir -p "$out"
  "$PY" "$ROOT/scripts/train_libero_short.py" \
    --manifest "$MANIFEST" --output-dir "$out" \
    --steps 25000 --batch-size 8 --workers 1 \
    --hidden 776 --experts 8 --top-k 2 --capacity-factor 3 \
    --learning-rate 1e-4 --warmup-steps 1000 --min-lr-ratio 0.1 \
    --seed 20260834 --memory-cap-gib 50 \
    --router-supervision-weight 0.02 --phase-class-weighting inverse_sqrt \
    --action-route-conditioning --gripper-classifier \
    --gripper-loss-weight "$weight" --initial-window-repeats 4 \
    --language-mode tokens --use-wrist --mode joint \
    >"$out/train.log" 2>&1
  "$PY" "$ROOT/scripts/evaluate_libero_open_loop.py" \
    --manifest "$MANIFEST" --checkpoint "$out/model_final.pt" \
    --output "$out/openloop_test512.json" --split test --max-windows 512 \
    --batch-size 8 --flow-steps 8 --seed 20260830 --memory-cap-gib 50
}

run_one 0.2 & p1=$!
run_one 0.5 & p2=$!
failed=0
for pid in "$p1" "$p2"; do
  if ! wait "$pid"; then failed=1; fi
done
exit "$failed"

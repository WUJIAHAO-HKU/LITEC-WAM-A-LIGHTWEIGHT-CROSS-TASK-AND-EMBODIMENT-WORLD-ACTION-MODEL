#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/libero_four_suite_v2_phase_language_gripper_correct.json"
OUT="$ROOT/results/phase11_grippercorrect_startpad4_w0p2_route0p02_h776_seed20260834"
export PYTHONPATH="$ROOT/src"

mkdir -p "$OUT"
"$PY" "$ROOT/scripts/train_libero_short.py" \
  --manifest "$MANIFEST" --output-dir "$OUT" \
  --steps 25000 --batch-size 8 --workers 1 \
  --hidden 776 --experts 8 --top-k 2 --capacity-factor 3 \
  --learning-rate 1e-4 --warmup-steps 1000 --min-lr-ratio 0.1 \
  --seed 20260834 --memory-cap-gib 50 \
  --router-supervision-weight 0.02 --phase-class-weighting inverse_sqrt \
  --action-route-conditioning --gripper-classifier \
  --gripper-loss-weight 0.2 --initial-window-repeats 4 \
  --language-mode tokens --use-wrist --mode joint \
  >"$OUT/train.log" 2>&1

"$PY" "$ROOT/scripts/evaluate_libero_open_loop.py" \
  --manifest "$MANIFEST" --checkpoint "$OUT/model_final.pt" \
  --output "$OUT/openloop_test512.json" --split test --max-windows 512 \
  --batch-size 8 --flow-steps 8 --seed 20260830 --memory-cap-gib 50

"$PY" "$ROOT/scripts/evaluate_libero_open_loop.py" \
  --manifest "$MANIFEST" --checkpoint "$OUT/model_final.pt" \
  --output "$OUT/openloop_initial512_seed0.json" --split test \
  --max-windows 512 --batch-size 8 --flow-steps 8 --seed 0 \
  --initial-windows-only --memory-cap-gib 50

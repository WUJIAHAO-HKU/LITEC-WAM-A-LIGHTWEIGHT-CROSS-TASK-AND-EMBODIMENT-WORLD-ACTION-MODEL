#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
SEEDS=(20260830 20260831 20260832 20260833 20260834)

pids=()
for seed in "${SEEDS[@]}"; do
  base="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed${seed}/model_final.pt"
  out="$ROOT/results/phase1362_context_zero_seed${seed}"; mkdir -p "$out"
  "$PY" "$ROOT/scripts/train_libero_latent_feedback.py" \
    --checkpoint "$base" --manifest "$MANIFEST" --output-dir "$out" \
    --feedback-mode zero --steps 3000 --batch-size 16 --workers 1 \
    --learning-rate 3e-4 --bottleneck 128 --max-delta 0.5 --flow-steps 8 \
    --validation-windows 64 --seed "$seed" >"$out/train.log" 2>&1 &
  pids+=("$!")
done
failed=0; for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

pids=()
for seed in "${SEEDS[@]}"; do
  base="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed${seed}/model_final.pt"
  context="$ROOT/results/phase1362_context_zero_seed${seed}/adapter_final.pt"
  out="$ROOT/results/phase1362_world_latent_seed${seed}"; mkdir -p "$out"
  "$PY" "$ROOT/scripts/train_libero_world_innovation_feedback.py" \
    --checkpoint "$base" --context-adapter "$context" --manifest "$MANIFEST" \
    --output-dir "$out" --feedback-mode latent --steps 3000 --batch-size 16 \
    --workers 1 --learning-rate 3e-4 --bottleneck 128 --max-delta 0.25 \
    --flow-steps 8 --validation-windows 128 --seed "$seed" >"$out/train.log" 2>&1 &
  pids+=("$!")
done
failed=0; for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
exit "$failed"

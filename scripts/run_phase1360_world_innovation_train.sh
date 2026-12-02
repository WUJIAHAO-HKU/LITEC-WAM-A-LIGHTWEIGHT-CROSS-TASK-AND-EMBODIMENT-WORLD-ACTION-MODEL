#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
BASE="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed20260829/model_final.pt"
CONTEXT="$ROOT/results/phase1350_latent_feedback_zero_seed20260829/adapter_final.pt"
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
pids=()
for mode in latent zero; do
  out="$ROOT/results/phase1360_world_innovation_${mode}_seed20260829"; mkdir -p "$out"
  "$PY" "$ROOT/scripts/train_libero_world_innovation_feedback.py" \
    --checkpoint "$BASE" --context-adapter "$CONTEXT" --manifest "$MANIFEST" \
    --output-dir "$out" --feedback-mode "$mode" --steps 3000 --batch-size 24 \
    --workers 2 --learning-rate 3e-4 --bottleneck 128 --max-delta 0.25 \
    --flow-steps 8 --validation-windows 512 --seed 20260829 >"$out/train.log" 2>&1 &
  pids+=("$!")
done
failed=0; for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
exit "$failed"

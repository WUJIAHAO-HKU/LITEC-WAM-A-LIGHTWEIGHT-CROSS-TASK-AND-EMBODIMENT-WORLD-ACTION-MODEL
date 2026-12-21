#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

pids=()
for seed in 20260829 20260830 20260831 20260832 20260833 20260834; do
  for mode in latent zero; do
    # Reuse the already completed seed-20260829 adapters.
    if [[ "$seed" == 20260829 ]]; then continue; fi
    base="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed${seed}/model_final.pt"
    out="$ROOT/results/phase1352_feedback_${mode}_seed${seed}"
    mkdir -p "$out"
    "$PY" "$ROOT/scripts/train_libero_latent_feedback.py" \
      --checkpoint "$base" --manifest "$MANIFEST" --output-dir "$out" \
      --feedback-mode "$mode" --steps 3000 --batch-size 16 --workers 1 \
      --learning-rate 3e-4 --bottleneck 128 --max-delta 0.5 \
      --flow-steps 8 --validation-windows 256 --seed "$seed" \
      >"$out/train.log" 2>&1 &
    pids+=("$!")
  done
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
exit "$failed"

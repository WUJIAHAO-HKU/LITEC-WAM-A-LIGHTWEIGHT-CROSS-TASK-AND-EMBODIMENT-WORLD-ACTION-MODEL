#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
OUTPUT=results/phase66_eiwam_wipe_weight_line_search
LEFT=results/phase55v3_eiwam_wipe_the_table_lr1e4_native16_s2000/adapter_best_firststep.pt
RIGHT=results/phase60_eiwam_wipe_p14x4_lr2e5_s2500/adapter_best_firststep.pt
ALPHAS=(0.5 0.75 1.25 1.5)

env PYTHONPATH=src "$PYTHON" scripts/interpolate_eiwam_adapters.py \
  --left "$LEFT" --right "$RIGHT" --alphas "${ALPHAS[@]}" \
  --output-dir "$OUTPUT"

pids=()
for alpha in "${ALPHAS[@]}"; do
  label="${alpha/./p}"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --adapter-checkpoint "$OUTPUT/adapter_alpha_${label}.pt" \
    --feature-cache-root "$CACHE" --split val --tasks wipe_the_table \
    --anchor-weights 1.0 --state-mode calibrated-derived \
    --batch-size 128 --workers 0 --max-windows 4096 --primary-only \
    --joint-thresholds 0.03 0.05 0.08 0.10 \
    --gripper-thresholds 0.0005 0.001 0.002 \
    --output "$OUTPUT/strict_val_alpha_${label}.json" \
    > "/tmp/eiwam_phase66_eval_${label}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
touch "$OUTPUT/complete"

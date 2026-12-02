#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASK=turn_on_the_light_switch

common=(
  --manifest "$MANIFEST"
  --base-checkpoint "$BASE"
  --feature-cache-root "$CACHE"
  --split val
  --tasks "$TASK"
  --anchor-weights 1.0
  --state-mode calibrated-derived
  --batch-size 64
  --workers 2
  --max-windows 2048
  --joint-thresholds 0.03 0.05 0.08 0.10
  --gripper-thresholds 0.0005 0.001 0.002
)

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
  "${common[@]}" \
  --adapter-checkpoint results/phase53_eiwam_light_calibrated_s3000/adapter_best.pt \
  --output results/phase53_eiwam_light_calibrated_s3000/strict_val_compare.json \
  > /tmp/eval_baseline_compare.log 2>&1 &
baseline_pid=$!

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
  "${common[@]}" \
  --adapter-checkpoint results/phase53_eiwam_light_calibrated_anchorheavy_s1000/adapter_best.pt \
  --output results/phase53_eiwam_light_calibrated_anchorheavy_s1000/strict_val_compare.json \
  > /tmp/eval_anchorheavy_compare.log 2>&1 &
anchor_pid=$!

baseline_status=0
anchor_status=0
wait "$baseline_pid" || baseline_status=$?
wait "$anchor_pid" || anchor_status=$?
printf 'statuses=%s,%s\n' "$baseline_status" "$anchor_status"
exit $((baseline_status != 0 || anchor_status != 0))

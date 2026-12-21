#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_fastlane_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
CANONICAL=results/phase54_eiwam_arx5_fastlane_firststep_s4000
TASKS=(turn_on_the_light_switch hang_the_cup press_the_button wipe_the_table)

while [[ ! -f "$CANONICAL/summary.json" || \
         ! -f "$CANONICAL/adapter_best_firststep.pt" ]]; do
  sleep 30
done

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
  scripts/evaluate_eiwam_arx5.py \
  --manifest "$MANIFEST" --base-checkpoint "$BASE" \
  --adapter-checkpoint "$CANONICAL/adapter_best_firststep.pt" \
  --feature-cache-root "$CACHE" --split val --tasks "${TASKS[@]}" \
  --anchor-weights 1.0 --state-mode calibrated-derived \
  --batch-size 64 --workers 0 --max-windows 6144 \
  --joint-thresholds 0.03 0.05 0.08 0.10 \
  --gripper-thresholds 0.0005 0.001 0.002 \
  --output "$CANONICAL/strict_val.json" \
  > /tmp/eiwam_fastlane_eval.log 2>&1

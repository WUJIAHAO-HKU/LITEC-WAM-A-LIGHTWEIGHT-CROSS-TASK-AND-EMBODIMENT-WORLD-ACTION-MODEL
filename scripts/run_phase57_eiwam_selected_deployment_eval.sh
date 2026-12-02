#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
OUTPUT=results/phase57_eiwam_selected_deployment_eval
mkdir -p "$OUTPUT"

TASKS=(turn_on_the_light_switch hang_the_cup press_the_button wipe_the_table)
CHECKPOINTS=(
  results/phase55v3_eiwam_turn_on_the_light_switch_lr1e4_native16_s2000/adapter_best_firststep.pt
  results/phase56_eiwam_hang_the_cup_g16_lr2e5_s2000/adapter_best_firststep.pt
  results/phase55v3_eiwam_press_the_button_lr1e4_native16_s2000/adapter_best_firststep.pt
  results/phase55v3_eiwam_wipe_the_table_lr1e4_native16_s2000/adapter_best_firststep.pt
)

pids=()
for index in "${!TASKS[@]}"; do
  task="${TASKS[$index]}"
  checkpoint="${CHECKPOINTS[$index]}"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --adapter-checkpoint "$checkpoint" --feature-cache-root "$CACHE" \
    --split val --tasks "$task" --anchor-weights 1.0 \
    --state-mode calibrated-derived --batch-size 128 --workers 0 \
    --max-windows 4096 --deployment-only --max-joint-step-sweep 0.08 \
    --joint-thresholds 0.03 0.05 0.08 0.10 \
    --gripper-thresholds 0.0005 0.001 0.002 \
    --output "$OUTPUT/${task}.json" \
    > "/tmp/eiwam_phase57_${task}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid"
done
touch "$OUTPUT/complete"

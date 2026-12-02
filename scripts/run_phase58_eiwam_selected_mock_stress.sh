#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
OUTPUT=results/phase58_eiwam_selected_mock_stress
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
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
    scripts/stress_eiwam_robochallenge_mock.py \
    --base-checkpoint "$BASE" --adapter-checkpoint "$checkpoint" \
    --manifest "$MANIFEST" --task "$task" --steps 50 \
    --max-joint-step 0.08 --output "$OUTPUT/${task}.json" \
    > "/tmp/eiwam_phase58_${task}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid"
done
touch "$OUTPUT/complete"

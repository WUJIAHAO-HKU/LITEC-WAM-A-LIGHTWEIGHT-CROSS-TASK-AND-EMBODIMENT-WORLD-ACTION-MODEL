#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_fastlane_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
INITIAL=results/phase53_eiwam_light_full_firststep_s3000/adapter_selected.pt
TASKS=(turn_on_the_light_switch hang_the_cup press_the_button wipe_the_table)

run_variant() {
  local name="$1"
  local learning_rate="$2"
  local first_step_weight="$3"
  local output="results/${name}"
  local log="/tmp/${name}.log"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/train_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --initial-adapter-checkpoint "$INITIAL" --output-dir "$output" \
    --feature-cache-root "$CACHE" --train-tasks "${TASKS[@]}" \
    --state-mode calibrated-derived --sampling-mode task-robot-balanced \
    --steps 4000 --batch-size 64 --workers 4 --learning-rate "$learning_rate" \
    --eval-every 250 --val-batches 48 --max-val-windows 6144 --flow-steps 12 \
    --anchor-weight 1.0 --flow-loss-weight 0.25 --anchor-loss-weight 2.0 \
    --first-step-loss-weight "$first_step_weight" \
    > "$log" 2>&1 &
  pids+=("$!")
}

pids=()
run_variant phase54_eiwam_arx5_fastlane_lr3e4_fs4_s4000 3e-4 4.0
run_variant phase54_eiwam_arx5_fastlane_lr5e5_fs4_s4000 5e-5 4.0
run_variant phase54_eiwam_arx5_fastlane_lr1e4_fs8_s4000 1e-4 8.0
run_variant phase54_eiwam_arx5_fastlane_lr2e4_fs6_s4000 2e-4 6.0

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"

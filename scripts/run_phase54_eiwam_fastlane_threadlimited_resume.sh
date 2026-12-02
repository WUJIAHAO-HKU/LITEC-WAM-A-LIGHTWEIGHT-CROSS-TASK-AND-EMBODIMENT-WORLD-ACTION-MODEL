#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_fastlane_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASKS=(turn_on_the_light_switch hang_the_cup press_the_button wipe_the_table)

NAMES=(
  phase54_eiwam_arx5_fastlane_firststep_s4000
  phase54_eiwam_arx5_fastlane_lr3e4_fs4_s4000
  phase54_eiwam_arx5_fastlane_lr5e5_fs4_s4000
  phase54_eiwam_arx5_fastlane_lr1e4_fs8_s4000
  phase54_eiwam_arx5_fastlane_lr2e4_fs6_s4000
)
LRS=(1e-4 3e-4 5e-5 1e-4 2e-4)
FIRST_STEP_WEIGHTS=(4.0 4.0 4.0 8.0 6.0)

run_variant() {
  local name="$1"
  local learning_rate="$2"
  local first_step_weight="$3"
  local output="results/${name}"
  local initial="${output}/adapter_latest.pt"
  local log="/tmp/${name}_threadlimited_resume.log"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    "$PYTHON" scripts/train_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --initial-adapter-checkpoint "$initial" --output-dir "$output" \
    --feature-cache-root "$CACHE" --train-tasks "${TASKS[@]}" \
    --state-mode calibrated-derived --sampling-mode task-robot-balanced \
    --steps 1750 --batch-size 64 --workers 0 --cpu-threads 2 \
    --learning-rate "$learning_rate" --eval-every 250 --val-batches 12 \
    --max-val-windows 1536 --flow-steps 12 --anchor-weight 1.0 \
    --flow-loss-weight 0.25 --anchor-loss-weight 2.0 \
    --first-step-loss-weight "$first_step_weight" \
    > "$log" 2>&1 &
  pids+=("$!")
}

pids=()
for index in "${!NAMES[@]}"; do
  run_variant "${NAMES[$index]}" "${LRS[$index]}" "${FIRST_STEP_WEIGHTS[$index]}"
  sleep 2
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

CANONICAL=results/phase54_eiwam_arx5_fastlane_firststep_s4000
if [[ -f "$CANONICAL/summary.json" && \
      -f "$CANONICAL/adapter_best_firststep.pt" ]]; then
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    "$PYTHON" scripts/evaluate_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --adapter-checkpoint "$CANONICAL/adapter_best_firststep.pt" \
    --feature-cache-root "$CACHE" --split val --tasks "${TASKS[@]}" \
    --anchor-weights 1.0 --state-mode calibrated-derived \
    --batch-size 64 --workers 0 --max-windows 6144 \
    --joint-thresholds 0.03 0.05 0.08 0.10 \
    --gripper-thresholds 0.0005 0.001 0.002 \
    --output "$CANONICAL/strict_val.json" \
    > /tmp/eiwam_fastlane_eval.log 2>&1 || status=1
fi
exit "$status"

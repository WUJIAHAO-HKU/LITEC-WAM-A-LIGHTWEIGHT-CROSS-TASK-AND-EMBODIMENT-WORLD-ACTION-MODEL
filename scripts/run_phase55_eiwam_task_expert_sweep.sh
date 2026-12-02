#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
SELECTION=results/phase54_eiwam_arx5_full_sweep_selection
FINAL_EVAL="$SELECTION/strict_val_selected_8192.json"
TASKS=(turn_on_the_light_switch hang_the_cup press_the_button wipe_the_table)
VARIANTS=(lr5e5_native8 lr1e4_native16)

# Never compete with the authoritative six-way selection or its 8192-window
# final evaluation. The supervisor writes FINAL_EVAL atomically at completion.
while [[ ! -s "$SELECTION/adapter_selected.pt" || ! -s "$FINAL_EVAL" ]]; do
  sleep 20
done

pids=()
for task in "${TASKS[@]}"; do
  if [[ "$task" == turn_on_the_light_switch ]]; then
    initial=results/phase53_eiwam_light_full_firststep_s3000/adapter_selected.pt
  else
    initial=results/phase54_eiwam_arx5_all_tasks_lr1e4_fs8_s6000/adapter_best_firststep.pt
  fi
  for variant in "${VARIANTS[@]}"; do
    case "$variant" in
      lr5e5_native8)
        lr=5e-5
        native_weight=8.0
        seed=20260901
        ;;
      lr1e4_native16)
        lr=1e-4
        native_weight=16.0
        seed=20260902
        ;;
    esac
    output="results/phase55v3_eiwam_${task}_${variant}_s2000"
    env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/train_eiwam_arx5.py \
      --manifest "$MANIFEST" --base-checkpoint "$BASE" \
      --initial-adapter-checkpoint "$initial" --output-dir "$output" \
      --feature-cache-root "$CACHE" --train-tasks "$task" \
      --state-mode calibrated-derived --sampling-mode task-robot-balanced \
      --steps 2000 --batch-size 64 --workers 0 --cpu-threads 2 \
      --learning-rate "$lr" --eval-every 500 --val-batches 16 \
      --max-val-windows 1024 --flow-steps 12 --anchor-weight 1.0 \
      --flow-loss-weight 0.25 --anchor-loss-weight 2.0 \
      --first-step-loss-weight 4.0 \
      --native-first-step-loss-weight "$native_weight" --seed "$seed" \
      > "/tmp/eiwam_phase55_train_${task}_${variant}.log" 2>&1 &
    pids+=("$!")
  done
done

for pid in "${pids[@]}"; do
  wait "$pid"
done

pids=()
for task in "${TASKS[@]}"; do
  for variant in "${VARIANTS[@]}"; do
    output="results/phase55v3_eiwam_${task}_${variant}_s2000"
    env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
      --manifest "$MANIFEST" --base-checkpoint "$BASE" \
      --adapter-checkpoint "$output/adapter_best_firststep.pt" \
      --feature-cache-root "$CACHE" --split val --tasks "$task" \
      --anchor-weights 1.0 --state-mode calibrated-derived \
      --batch-size 128 --workers 0 --max-windows 4096 --primary-only \
      --joint-thresholds 0.03 0.05 0.08 0.10 \
      --gripper-thresholds 0.0005 0.001 0.002 \
      --output "$output/strict_val_4096.json" \
      > "/tmp/eiwam_phase55_eval_${task}_${variant}.log" 2>&1 &
    pids+=("$!")
  done
done

for pid in "${pids[@]}"; do
  wait "$pid"
done

touch results/phase55v3_eiwam_task_expert_sweep.complete

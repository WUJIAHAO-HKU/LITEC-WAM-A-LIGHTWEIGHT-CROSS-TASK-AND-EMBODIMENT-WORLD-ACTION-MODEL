#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASKS=(hang_the_cup wipe_the_table)
VARIANTS=(g8_lr5e5 g16_lr2e5)

pids=()
for task in "${TASKS[@]}"; do
  if [[ "$task" == hang_the_cup ]]; then
    initial=results/phase55v3_eiwam_hang_the_cup_lr5e5_native8_s2000/adapter_best_firststep.pt
  else
    initial=results/phase55v3_eiwam_wipe_the_table_lr1e4_native16_s2000/adapter_best_firststep.pt
  fi
  for variant in "${VARIANTS[@]}"; do
    case "$variant" in
      g8_lr5e5)
        lr=5e-5
        gripper_weight=8.0
        seed=20260911
        ;;
      g16_lr2e5)
        lr=2e-5
        gripper_weight=16.0
        seed=20260912
        ;;
    esac
    output="results/phase56_eiwam_${task}_${variant}_s2000"
    env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/train_eiwam_arx5.py \
      --manifest "$MANIFEST" --base-checkpoint "$BASE" \
      --initial-adapter-checkpoint "$initial" --output-dir "$output" \
      --feature-cache-root "$CACHE" --train-tasks "$task" \
      --state-mode calibrated-derived --sampling-mode task-robot-balanced \
      --steps 2000 --batch-size 64 --workers 0 --cpu-threads 2 \
      --learning-rate "$lr" --eval-every 500 --val-batches 16 \
      --max-val-windows 1024 --flow-steps 12 --anchor-weight 1.0 \
      --flow-loss-weight 0.10 --anchor-loss-weight 2.0 \
      --first-step-loss-weight 4.0 --native-first-step-loss-weight 4.0 \
      --first-gripper-loss-weight "$gripper_weight" --seed "$seed" \
      > "/tmp/eiwam_phase56_train_${task}_${variant}.log" 2>&1 &
    pids+=("$!")
  done
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

pids=()
for task in "${TASKS[@]}"; do
  for variant in "${VARIANTS[@]}"; do
    output="results/phase56_eiwam_${task}_${variant}_s2000"
    env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
      --manifest "$MANIFEST" --base-checkpoint "$BASE" \
      --adapter-checkpoint "$output/adapter_best_firststep.pt" \
      --feature-cache-root "$CACHE" --split val --tasks "$task" \
      --anchor-weights 1.0 --state-mode calibrated-derived \
      --batch-size 128 --workers 0 --max-windows 4096 --primary-only \
      --joint-thresholds 0.03 0.05 0.08 0.10 \
      --gripper-thresholds 0.0005 0.001 0.002 \
      --output "$output/strict_val_4096.json" \
      > "/tmp/eiwam_phase56_eval_${task}_${variant}.log" 2>&1 &
    pids+=("$!")
  done
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

touch results/phase56_eiwam_hardtask_gripper_sweep.complete

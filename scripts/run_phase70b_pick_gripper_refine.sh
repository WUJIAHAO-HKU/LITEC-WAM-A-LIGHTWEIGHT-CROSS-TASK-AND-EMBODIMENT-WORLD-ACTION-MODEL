#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v3_6tasks.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
INITIAL=results/phase70_eiwam_pick_lr5e5_native8_g8_s2500/adapter_best_firststep.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASK=pick_out_the_green_blocks
VARIANTS=(lr1e5_n8_g16_p123x3 lr5e6_n8_g32_p123x4 lr1e5_n16_g16_p123x2)

pids=()
for variant in "${VARIANTS[@]}"; do
  case "$variant" in
    lr1e5_n8_g16_p123x3)
      lr=1e-5; native_weight=8.0; gripper_weight=16.0; phase_weight=3.0; seed=20260951
      ;;
    lr5e6_n8_g32_p123x4)
      lr=5e-6; native_weight=8.0; gripper_weight=32.0; phase_weight=4.0; seed=20260952
      ;;
    lr1e5_n16_g16_p123x2)
      lr=1e-5; native_weight=16.0; gripper_weight=16.0; phase_weight=2.0; seed=20260953
      ;;
  esac
  output="results/phase70b_eiwam_pick_${variant}_s1500"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/train_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --initial-adapter-checkpoint "$INITIAL" \
    --output-dir "$output" --feature-cache-root "$CACHE" \
    --available-cache-only --train-tasks "$TASK" \
    --state-mode calibrated-derived --sampling-mode task-robot-balanced \
    --steps 1500 --batch-size 64 --workers 0 --cpu-threads 2 \
    --learning-rate "$lr" --eval-every 375 --val-batches 16 \
    --max-val-windows 1024 --flow-steps 12 --anchor-weight 1.0 \
    --flow-loss-weight 0.25 --anchor-loss-weight 2.0 \
    --first-step-loss-weight 4.0 \
    --native-first-step-loss-weight "$native_weight" \
    --first-gripper-loss-weight "$gripper_weight" --seed "$seed" \
    --phase-sampling-multiplier "1=${phase_weight}" \
    --phase-sampling-multiplier "2=${phase_weight}" \
    --phase-sampling-multiplier "3=${phase_weight}" \
    > "/tmp/eiwam_phase70b_train_${variant}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
[[ "$status" -eq 0 ]]

pids=()
for variant in "${VARIANTS[@]}"; do
  output="results/phase70b_eiwam_pick_${variant}_s1500"
  for checkpoint in adapter_best_firststep adapter_latest; do
    env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
      --manifest "$MANIFEST" --base-checkpoint "$BASE" \
      --adapter-checkpoint "$output/${checkpoint}.pt" \
      --feature-cache-root "$CACHE" --split val --tasks "$TASK" \
      --anchor-weights 1.0 --state-mode calibrated-derived \
      --batch-size 128 --workers 0 --max-windows 4096 --primary-only \
      --joint-thresholds 0.03 0.05 0.08 0.10 \
      --gripper-thresholds 0.0005 0.001 0.002 \
      --output "$output/strict_val_${checkpoint}_4096.json" \
      > "/tmp/eiwam_phase70b_eval_${variant}_${checkpoint}.log" 2>&1 &
    pids+=("$!")
  done
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
[[ "$status" -eq 0 ]]
touch results/phase70b_eiwam_pick_gripper_refine.complete

#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v2_5tasks.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
INITIAL=results/phase69g_eiwam_water_interpolation/adapter_alpha_0p75.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASK=water_the_flowers
VARIANTS=(lr1e5_native16 lr5e6_native16_g2 lr1e5_native16_p1p4x2_g2)

pids=()
for variant in "${VARIANTS[@]}"; do
  extra=()
  case "$variant" in
    lr1e5_native16)
      lr=1e-5
      gripper_weight=0.0
      seed=20260941
      ;;
    lr5e6_native16_g2)
      lr=5e-6
      gripper_weight=2.0
      seed=20260942
      ;;
    lr1e5_native16_p1p4x2_g2)
      lr=1e-5
      gripper_weight=2.0
      seed=20260943
      extra+=(--phase-sampling-multiplier 1=2.0)
      extra+=(--phase-sampling-multiplier 4=2.0)
      ;;
  esac
  output="results/phase69i_eiwam_water_${variant}_s1000"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/train_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --initial-adapter-checkpoint "$INITIAL" \
    --output-dir "$output" --feature-cache-root "$CACHE" \
    --available-cache-only --train-tasks "$TASK" \
    --state-mode calibrated-derived --sampling-mode task-robot-balanced \
    --steps 1000 --batch-size 64 --workers 0 --cpu-threads 2 \
    --learning-rate "$lr" --eval-every 250 --val-batches 16 \
    --max-val-windows 1024 --flow-steps 12 --anchor-weight 1.0 \
    --flow-loss-weight 0.25 --anchor-loss-weight 2.0 \
    --first-step-loss-weight 4.0 --native-first-step-loss-weight 16.0 \
    --first-gripper-loss-weight "$gripper_weight" --seed "$seed" \
    "${extra[@]}" \
    > "/tmp/eiwam_phase69i_train_${variant}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
[[ "$status" -eq 0 ]]

pids=()
for variant in "${VARIANTS[@]}"; do
  output="results/phase69i_eiwam_water_${variant}_s1000"
  for checkpoint in adapter_latest adapter_best_firststep; do
    env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
      --manifest "$MANIFEST" --base-checkpoint "$BASE" \
      --adapter-checkpoint "$output/${checkpoint}.pt" \
      --feature-cache-root "$CACHE" --split val --tasks "$TASK" \
      --anchor-weights 1.0 --state-mode calibrated-derived \
      --batch-size 128 --workers 0 --max-windows 4096 --primary-only \
      --joint-thresholds 0.03 0.05 0.08 0.10 \
      --gripper-thresholds 0.0005 0.001 0.002 \
      --output "$output/strict_val_${checkpoint}_4096.json" \
      > "/tmp/eiwam_phase69i_eval_${variant}_${checkpoint}.log" 2>&1 &
    pids+=("$!")
  done
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
[[ "$status" -eq 0 ]]
touch results/phase69i_eiwam_water_peak_refine.complete

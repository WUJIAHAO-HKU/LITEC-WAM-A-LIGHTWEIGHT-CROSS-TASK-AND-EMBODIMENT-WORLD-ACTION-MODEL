#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASK=wipe_the_table
INITIAL=results/phase60_eiwam_wipe_p14x4_lr2e5_s2500/adapter_best_firststep.pt
VARIANTS=(progress_lr1e3_s3000 progress_phasefocus_lr3e4_s4000)

pids=()
for variant in "${VARIANTS[@]}"; do
  case "$variant" in
    progress_lr1e3_s3000)
      lr=1e-3; steps=3000; seed=20261001; phase_args=() ;;
    progress_phasefocus_lr3e4_s4000)
      lr=3e-4; steps=4000; seed=20261002
      phase_args=(--phase-sampling-multiplier 1=4.0 --phase-sampling-multiplier 4=2.0) ;;
  esac
  output="results/phase64_eiwam_wipe_${variant}"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/train_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --initial-adapter-checkpoint "$INITIAL" --output-dir "$output" \
    --feature-cache-root "$CACHE" --train-tasks "$TASK" \
    --state-mode calibrated-derived --sampling-mode task-robot-balanced \
    "${phase_args[@]}" --train-progress-only \
    --steps "$steps" --batch-size 64 --workers 0 --cpu-threads 2 \
    --learning-rate "$lr" --eval-every 500 --val-batches 16 \
    --max-val-windows 1024 --flow-steps 12 --anchor-weight 1.0 \
    --flow-loss-weight 0.10 --anchor-loss-weight 2.0 \
    --first-step-loss-weight 4.0 --native-first-step-loss-weight 16.0 \
    --first-gripper-loss-weight 0.0 --seed "$seed" \
    > "/tmp/eiwam_phase64_train_${variant}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

pids=()
for variant in "${VARIANTS[@]}"; do
  output="results/phase64_eiwam_wipe_${variant}"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --adapter-checkpoint "$output/adapter_best_firststep.pt" \
    --feature-cache-root "$CACHE" --split val --tasks "$TASK" \
    --anchor-weights 1.0 --state-mode calibrated-derived \
    --batch-size 128 --workers 0 --max-windows 4096 --primary-only \
    --joint-thresholds 0.03 0.05 0.08 0.10 \
    --gripper-thresholds 0.0005 0.001 0.002 \
    --output "$output/strict_val_4096.json" \
    > "/tmp/eiwam_phase64_eval_${variant}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
touch results/phase64_eiwam_wipe_progress_adapter.complete

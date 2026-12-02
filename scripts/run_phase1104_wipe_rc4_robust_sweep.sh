#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
manifest=manifests/robochallenge_arx5_eiwam_v1.json
eval_manifest=manifests/robochallenge_arx5_eiwam_v4_7tasks.json
base=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
initial=results/phase60_eiwam_wipe_p14x4_lr2e5_s2500/adapter_best_firststep.pt
cache=data/robochallenge_arx5_phase52_visual_cache
task=wipe_the_table

train_variant() {
  local name="$1"
  local boost="$2"
  local lr="$3"
  local steps="$4"
  local seed="$5"
  local out="results/phase1104_wipe_rc4_${name}"
  PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$python" scripts/train_eiwam_arx5.py \
    --manifest "$manifest" \
    --base-checkpoint "$base" \
    --initial-adapter-checkpoint "$initial" \
    --output-dir "$out" \
    --feature-cache-root "$cache" \
    --train-tasks "$task" \
    --state-mode calibrated-derived \
    --sampling-mode task-robot-balanced \
    --robot-sampling-multiplier "rc_arx5_4=$boost" \
    --phase-sampling-multiplier 1=4 \
    --phase-sampling-multiplier 4=4 \
    --steps "$steps" \
    --batch-size 64 \
    --workers 0 \
    --cpu-threads 2 \
    --learning-rate "$lr" \
    --eval-every 250 \
    --val-batches 16 \
    --max-val-windows 1024 \
    --flow-steps 12 \
    --anchor-weight 1.0 \
    --flow-loss-weight 0.10 \
    --anchor-loss-weight 2.0 \
    --first-step-loss-weight 4.0 \
    --native-first-step-loss-weight 16.0 \
    --first-gripper-loss-weight 0.0 \
    --seed "$seed" \
    >"$out.console.log" 2>&1
  printf 'TRAINED %s\n' "$name"
}

train_variant boost2 2 1e-5 1000 202609101 &
pid_a=$!
train_variant boost4 4 5e-6 1500 202609102 &
pid_b=$!
wait "$pid_a"
wait "$pid_b"

evaluate_variant() {
  local name="$1"
  local checkpoint="$2"
  local out="results/phase1104_wipe_rc4_${name}"
  mkdir -p "$out"
  PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$python" scripts/evaluate_eiwam_arx5.py \
    --manifest "$eval_manifest" \
    --base-checkpoint "$base" \
    --adapter-checkpoint "$checkpoint" \
    --feature-cache-root "$cache" \
    --split val \
    --tasks "$task" \
    --anchor-weights 1.0 \
    --state-mode calibrated-derived \
    --batch-size 128 \
    --workers 0 \
    --max-windows 4096 \
    --deployment-only \
    --max-joint-step-sweep 0.08 \
    --joint-thresholds 0.05 0.08 \
    --gripper-thresholds 0.001 0.002 \
    --output "$out/strict_val_by_robot_4096.json" \
    >"$out.eval.log" 2>&1
  printf 'EVALUATED %s\n' "$name"
}

evaluate_variant boost2 \
  results/phase1104_wipe_rc4_boost2/adapter_best_firststep.pt &
eval_a=$!
evaluate_variant boost4 \
  results/phase1104_wipe_rc4_boost4/adapter_best_firststep.pt &
eval_b=$!
wait "$eval_a"
wait "$eval_b"

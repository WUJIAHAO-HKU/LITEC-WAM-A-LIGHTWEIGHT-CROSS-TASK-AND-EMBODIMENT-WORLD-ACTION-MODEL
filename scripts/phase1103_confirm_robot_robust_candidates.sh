#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out=results/phase1103_arx5_robot_robust_test_confirmation
mkdir -p "$out"

run_eval() {
  local name="$1"
  local task="$2"
  local adapter="$3"
  PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/libero/bin/python \
    scripts/evaluate_eiwam_arx5.py \
    --manifest manifests/robochallenge_arx5_eiwam_v4_7tasks.json \
    --base-checkpoint results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt \
    --adapter-checkpoint "$adapter" \
    --feature-cache-root data/robochallenge_arx5_phase52_visual_cache \
    --split test \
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
    --output "$out/$name.json" \
    >"$out/$name.log" 2>&1
  printf 'DONE %s\n' "$name"
}

run_eval water_current water_the_flowers \
  results/phase72_eiwam_full_arx5_selection/adapters/water_the_flowers.pt
run_eval water_robust_candidate water_the_flowers \
  results/phase69i_eiwam_water_lr1e5_native16_s1000/adapter_best_firststep.pt
run_eval hang_current hang_the_cup \
  results/phase72_eiwam_full_arx5_selection/adapters/hang_the_cup.pt
run_eval hang_robust_candidate hang_the_cup \
  results/phase56_eiwam_hang_the_cup_g8_lr5e5_s2000/adapter_best_firststep.pt

#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
manifest=manifests/robochallenge_arx5_eiwam_v4_7tasks.json
base=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
adapter=results/phase56_eiwam_hang_the_cup_g16_lr2e5_s2000/adapter_best_firststep.pt
cache=data/robochallenge_arx5_phase52_visual_cache
root=results/phase1109_hang_residual_test_gate
mkdir -p "$root"

evaluate_one() {
  local name="$1" calibration="${2:-}"
  local command=("$python" scripts/evaluate_eiwam_arx5.py
    --manifest "$manifest" --base-checkpoint "$base"
    --adapter-checkpoint "$adapter" --feature-cache-root "$cache"
    --split test --tasks hang_the_cup --anchor-weights 1.0
    --state-mode calibrated-derived --batch-size 128 --workers 0
    --max-windows 4096 --deployment-only --max-joint-step-sweep 0.08
    --joint-thresholds 0.05 0.08 --gripper-thresholds 0.001 0.002
    --output "$root/$name.json")
  if [[ -n "$calibration" ]]; then command+=(--gripper-calibration "$calibration"); fi
  PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "${command[@]}" >"$root/$name.log" 2>&1
  printf 'TESTED %s\n' "$name"
}

evaluate_one baseline & pid_a=$!
evaluate_one current_h128 \
  results/phase1108_hang_robust_residual/current_tail0p0/candidate_h128_margin05.json & pid_b=$!
evaluate_one context_h128 \
  results/phase1108_hang_robust_residual/context_plan_history_tail0p0/candidate_h128_margin05.json & pid_c=$!
wait "$pid_a"; wait "$pid_b"; wait "$pid_c"

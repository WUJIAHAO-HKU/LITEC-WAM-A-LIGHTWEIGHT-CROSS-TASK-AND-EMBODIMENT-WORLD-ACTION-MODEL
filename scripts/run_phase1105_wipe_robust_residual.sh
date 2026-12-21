#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
manifest=manifests/robochallenge_arx5_eiwam_v4_7tasks.json
base=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
adapter=results/phase60_eiwam_wipe_p14x4_lr2e5_s2500/adapter_best_firststep.pt
cache=data/robochallenge_arx5_phase52_visual_cache
root=results/phase1105_wipe_robust_residual
mkdir -p "$root"

fit_one() {
  local mode="$1"
  local tail="$2"
  local name="${mode}_tail${tail/./p}"
  local out="$root/$name"
  mkdir -p "$out"
  PYTHONPATH=scripts:src CUDA_VISIBLE_DEVICES=0 "$python" \
    scripts/fit_eiwam_action_residual_mlp.py \
    --manifest "$manifest" \
    --base-checkpoint "$base" \
    --adapter-checkpoint "$adapter" \
    --feature-cache-root "$cache" \
    --task wipe_the_table \
    --max-windows 65536 \
    --batch-size 256 \
    --epochs 80 \
    --feature-mode "$mode" \
    --tail-fraction "$tail" \
    --output "$out/selected.json" \
    >"$out/fit.log" 2>&1
  printf 'FITTED %s\n' "$name"
}

fit_one current 0.0 &
pid_a=$!
fit_one current 0.1 &
pid_b=$!
fit_one context_plan_history 0.0 &
pid_c=$!
fit_one context_plan_history 0.1 &
pid_d=$!
wait "$pid_a"
wait "$pid_b"
wait "$pid_c"
wait "$pid_d"

evaluate_one() {
  local calibration="$1"
  local parent
  parent="$(dirname "$calibration")"
  local name
  name="$(basename "$parent")__$(basename "$calibration" .json)"
  PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$python" scripts/evaluate_eiwam_arx5.py \
    --manifest "$manifest" \
    --base-checkpoint "$base" \
    --adapter-checkpoint "$adapter" \
    --feature-cache-root "$cache" \
    --split val \
    --tasks wipe_the_table \
    --anchor-weights 1.0 \
    --state-mode calibrated-derived \
    --batch-size 128 \
    --workers 0 \
    --max-windows 4096 \
    --deployment-only \
    --max-joint-step-sweep 0.08 \
    --joint-thresholds 0.05 0.08 \
    --gripper-thresholds 0.001 0.002 \
    --gripper-calibration "$calibration" \
    --output "$root/eval_${name}.json" \
    >"$root/eval_${name}.log" 2>&1
  printf 'EVALUATED %s\n' "$name"
}

pids=()
for calibration in "$root"/*/candidate_*.json; do
  evaluate_one "$calibration" &
  pids+=("$!")
  if [[ "${#pids[@]}" -eq 4 ]]; then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
done
for pid in "${pids[@]}"; do wait "$pid"; done

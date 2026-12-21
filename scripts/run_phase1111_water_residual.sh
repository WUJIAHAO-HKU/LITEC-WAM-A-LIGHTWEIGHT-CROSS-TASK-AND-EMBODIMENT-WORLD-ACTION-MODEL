#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
manifest=manifests/robochallenge_arx5_eiwam_v4_7tasks.json
base=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
adapter=results/phase69i_eiwam_water_lr1e5_native16_p1p4x2_g2_s1000/adapter_best_firststep.pt
cache=data/robochallenge_arx5_phase52_visual_cache
root=results/phase1111_water_residual
mkdir -p "$root"

fit_one() {
  local mode="$1"
  local out="$root/$mode"
  mkdir -p "$out"
  PYTHONPATH=scripts:src CUDA_VISIBLE_DEVICES=0 "$python" scripts/fit_eiwam_action_residual_mlp.py \
    --manifest "$manifest" --base-checkpoint "$base" --adapter-checkpoint "$adapter" \
    --feature-cache-root "$cache" --task water_the_flowers --max-windows 65536 \
    --batch-size 256 --epochs 80 --feature-mode "$mode" --tail-fraction 0 \
    --output "$out/selected.json" >"$out/fit.log" 2>&1
  printf 'FITTED %s\n' "$mode"
}

fit_one current & pid_a=$!
fit_one context_plan_history & pid_b=$!
wait "$pid_a"; wait "$pid_b"

evaluate_one() {
  local calibration="$1"
  local parent name
  parent="$(dirname "$calibration")"; name="$(basename "$parent")__$(basename "$calibration" .json)"
  PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$python" scripts/evaluate_eiwam_arx5.py \
    --manifest "$manifest" --base-checkpoint "$base" --adapter-checkpoint "$adapter" \
    --feature-cache-root "$cache" --split val --tasks water_the_flowers --anchor-weights 1.0 \
    --state-mode calibrated-derived --batch-size 128 --workers 0 --max-windows 4096 \
    --deployment-only --max-joint-step-sweep 0.08 --joint-thresholds 0.05 0.08 \
    --gripper-thresholds 0.001 0.002 --gripper-calibration "$calibration" \
    --output "$root/eval_${name}.json" >"$root/eval_${name}.log" 2>&1
  printf 'EVALUATED %s\n' "$name"
}

pids=()
for calibration in "$root"/*/candidate_*.json; do
  evaluate_one "$calibration" & pids+=("$!")
  if [[ "${#pids[@]}" -eq 3 ]]; then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
done
for pid in "${pids[@]}"; do wait "$pid"; done

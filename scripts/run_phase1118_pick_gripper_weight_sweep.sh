#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
root=results/phase1118_pick_gripper_weight_sweep
"$python" scripts/make_phase1118_pick_weight_sweep.py

evaluate_one() {
  local calibration="$1" name
  name="$(basename "$calibration" .json)"
  PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$python" scripts/evaluate_eiwam_arx5.py \
    --manifest manifests/robochallenge_arx5_eiwam_v4_7tasks.json \
    --base-checkpoint results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt \
    --adapter-checkpoint results/phase70b_eiwam_pick_lr5e6_n8_g32_p123x4_s1500/adapter_best_firststep.pt \
    --feature-cache-root data/robochallenge_arx5_phase52_visual_cache \
    --split val --tasks pick_out_the_green_blocks --anchor-weights 1.0 \
    --state-mode calibrated-derived --batch-size 128 --workers 0 --max-windows 4096 \
    --deployment-only --max-joint-step-sweep 0.08 --joint-thresholds 0.05 0.08 \
    --gripper-thresholds 0.001 0.002 --gripper-calibration "$calibration" \
    --output "$root/eval_${name}.json" >"$root/eval_${name}.log" 2>&1
  printf 'EVALUATED %s\n' "$name"
}

pids=()
for calibration in "$root"/calibration_alpha_*.json; do
  evaluate_one "$calibration" & pids+=("$!")
  if [[ "${#pids[@]}" -eq 5 ]]; then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
done
for pid in "${pids[@]}"; do wait "$pid"; done

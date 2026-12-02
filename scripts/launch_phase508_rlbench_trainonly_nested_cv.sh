#!/usr/bin/env bash
set -euo pipefail

root=/root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
manifest="$root/manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
base="$root/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
feature_cache="$root/data/rlbench_mt15_feature_cache"
spatial_cache="$root/data/rlbench_mt15_spatial_cache_g16"
phase_root="$root/results/phase508_rlbench_trainonly_nested_cv"

mkdir -p "$phase_root"
export PYTHONPATH="$root/src:$root/scripts"

common=(
  "$python" -u "$root/scripts/train_eiwam_rlbench.py"
  --manifest "$manifest"
  --base-checkpoint "$base"
  --steps 15000
  --batch-size 16
  --workers 4
  --cpu-threads 4
  --learning-rate 2e-4
  --weight-decay 1e-4
  --adapter-rank 32
  --latent-action-dim 32
  --task-action-rank 128
  --flow-steps 12
  --anchor-weight 1.0
  --flow-loss-weight 1.0
  --anchor-loss-weight 0.5
  --first-step-loss-weight 1.0
  --first-gripper-loss-weight 2.0
  --eval-every 500
  --val-batches 100
  --feature-cache-root "$feature_cache"
  --spatial-cache-root "$spatial_cache"
  --spatial-grid-size 16
  --spatial-encoder-kind flat_plus_query
  --spatial-warmup-steps 1500
  --sampling-mode task-phase-balanced
)

pids=()
for seed in 20260905 20260906 20260907; do
  out="$phase_root/seed_$seed"
  mkdir -p "$out"
  "${common[@]}" --seed "$seed" --output-dir "$out" >"$out/train.log" 2>&1 &
  pid=$!
  printf '%s\n' "$pid" >"$out/train.pid"
  pids+=("$pid")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"

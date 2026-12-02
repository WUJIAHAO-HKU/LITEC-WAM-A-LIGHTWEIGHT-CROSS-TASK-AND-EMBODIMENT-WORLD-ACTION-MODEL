#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST="$ROOT/manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
INITIAL="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
FEATURES="$ROOT/data/rlbench_mt15_feature_cache"
SPATIAL="$ROOT/data/rlbench_mt15_spatial_cache_g16"
OUT="$ROOT/results/phase524_rlbench_put_task_isolated_action_adapter"
TASK=put_umbrella_in_umbrella_stand

mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"

run_seed() {
  local seed="$1"
  local seed_out="$OUT/seed_$seed"
  mkdir -p "$seed_out"
  "$PYTHON" -u "$ROOT/scripts/train_eiwam_rlbench.py" \
    --manifest "$MANIFEST" \
    --base-checkpoint "$BASE" \
    --initial-adapter-checkpoint "$INITIAL" \
    --output-dir "$seed_out" \
    --dataset-tasks "$TASK" \
    --task-action-up-only \
    --steps 6000 \
    --batch-size 16 \
    --workers 4 \
    --cpu-threads 4 \
    --learning-rate 1e-4 \
    --weight-decay 1e-4 \
    --adapter-rank 32 \
    --latent-action-dim 32 \
    --task-action-rank 128 \
    --flow-steps 12 \
    --anchor-weight 1.0 \
    --flow-loss-weight 1.0 \
    --anchor-loss-weight 0.5 \
    --first-step-loss-weight 1.0 \
    --first-gripper-loss-weight 2.0 \
    --eval-every 250 \
    --val-batches 100 \
    --feature-cache-root "$FEATURES" \
    --spatial-cache-root "$SPATIAL" \
    --spatial-grid-size 16 \
    --spatial-encoder-kind flat_plus_query \
    --sampling-mode task-phase-balanced \
    --seed "$seed" > "$seed_out/train.log" 2>&1
}

pids=()
for seed in 20260917 20260918 20260919; do
  run_seed "$seed" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"

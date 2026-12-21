#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
MANIFEST="$ROOT/manifests/robochallenge_arx5_eiwam_v4_7tasks.json"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
INITIAL="$ROOT/results/phase72_eiwam_full_arx5_selection/adapters/arrange_flowers.pt"
CACHE="$ROOT/data/robochallenge_arx5_phase52_visual_cache"
export PYTHONPATH="$ROOT/src"

run_one() {
  local variant="$1" extra="$2"
  local out="$ROOT/results/phase1302_isolation_ablation_${variant}"
  mkdir -p "$out"
  if test -s "$out/summary.json"; then return 0; fi
  # shellcheck disable=SC2086
  "$PY" "$ROOT/scripts/train_eiwam_arx5_isolation_ablation.py" \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --initial-adapter-checkpoint "$INITIAL" --output-dir "$out" \
    --feature-cache-root "$CACHE" --available-cache-only \
    --state-mode calibrated-derived --sampling-mode task-robot-balanced \
    --steps 500 --batch-size 128 --workers 0 --cpu-threads 4 \
    --learning-rate 1e-4 --weight-decay 1e-4 \
    --adapter-rank 16 --latent-action-dim 16 \
    --flow-steps 12 --anchor-weight 1.0 \
    --flow-loss-weight 0.25 --anchor-loss-weight 2.0 \
    --first-step-loss-weight 4.0 --native-first-step-loss-weight 16.0 \
    --eval-every 100 --val-batches 8 --max-val-windows 1024 \
    --seed 20260916 $extra >"$out/train.log" 2>&1
}

run_one isolated "" & left=$!
run_one shared_temporal "--unfreeze-shared-temporal" & right=$!
wait "$left"
wait "$right"

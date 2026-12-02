#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
FAST_MANIFEST=manifests/robochallenge_arx5_eiwam_fastlane_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
LIGHT_TASK=turn_on_the_light_switch
OTHER_TASKS=(hang_the_cup press_the_button wipe_the_table)
ALL_TASKS=(turn_on_the_light_switch hang_the_cup press_the_button wipe_the_table)
LIGHT_RESULT=results/phase53_eiwam_light_full_firststep_s3000
ALL_RESULT=results/phase54_eiwam_arx5_all_tasks_firststep_s6000
FAST_RESULT=results/phase54_eiwam_arx5_fastlane_firststep_s4000

"$PYTHON" scripts/build_arx5_balanced_subset_manifest.py \
  --input "$MANIFEST" --output "$FAST_MANIFEST" \
  --train-per-task 48 --val-per-task 12

wait_for_light_cache_slots() {
  while pgrep -f "precompute_arx5_visual_features.py.*--tasks ${LIGHT_TASK}.*--shard-index [0-5]" >/dev/null; do
    sleep 20
  done
}

run_cache_group() {
  local manifest="$1"
  shift
  local pids=()
  local shard
  for shard in "$@"; do
    env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
      scripts/precompute_arx5_visual_features.py \
      --manifest "$manifest" --base-checkpoint "$BASE" --output-root "$CACHE" \
      --tasks "${OTHER_TASKS[@]}" --splits train val --batch-size 256 \
      --num-shards 8 --shard-index "$shard" \
      > "/tmp/eiwam_cache_other_${shard}.log" 2>&1 &
    pids+=("$!")
  done
  local pid
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
}

run_fast_cache_group() {
  local pids=()
  local shard
  for shard in 0 1 2 3 4 5; do
    env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
      scripts/precompute_arx5_visual_features.py \
      --manifest "$FAST_MANIFEST" --base-checkpoint "$BASE" --output-root "$CACHE" \
      --tasks "${OTHER_TASKS[@]}" --splits train val --batch-size 256 \
      --num-shards 8 --shard-index "$shard" \
      > "/tmp/eiwam_cache_other_${shard}.log" 2>&1 &
    pids+=("$!")
  done
  # Light shards 6/7 currently occupy the last two cache slots.  As soon as
  # they finish, reuse those slots instead of waiting for fast-lane shards 0-5.
  while pgrep -f "precompute_arx5_visual_features.py.*--tasks ${LIGHT_TASK}.*--splits train val" >/dev/null; do
    sleep 20
  done
  for shard in 6 7; do
    env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
      scripts/precompute_arx5_visual_features.py \
      --manifest "$FAST_MANIFEST" --base-checkpoint "$BASE" --output-root "$CACHE" \
      --tasks "${OTHER_TASKS[@]}" --splits train val --batch-size 256 \
      --num-shards 8 --shard-index "$shard" \
      > "/tmp/eiwam_cache_other_${shard}.log" 2>&1 &
    pids+=("$!")
  done
  local pid
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
}

wait_for_light_cache_slots
run_fast_cache_group

verify_cache() {
  local manifest="$1"
env PYTHONPATH=src CACHE_ROOT="$CACHE" MANIFEST_PATH="$manifest" \
  "$PYTHON" - <<'PY'
import json
import os
from pathlib import Path

import numpy as np

manifest = json.loads(Path(os.environ["MANIFEST_PATH"]).read_text())
cache_root = Path(os.environ["CACHE_ROOT"])
selected = [row for row in manifest["episodes"] if row["split"] in {"train", "val"}]
interval = int(manifest["temporal_contract"]["frame_interval"])
missing = []
invalid = []
for row in selected:
    path = cache_root / row["task"] / f"{row['episode_name']}.npy"
    if not path.is_file():
        missing.append(str(path))
        continue
    value = np.load(path, mmap_mode="r")
    expected = ((int(row["frames"]) + interval - 1) // interval, 3, 776)
    if value.shape != expected or value.dtype != np.float16:
        invalid.append((str(path), value.shape, str(value.dtype), expected))
if missing or invalid:
    raise SystemExit(f"cache verification failed missing={missing[:5]} invalid={invalid[:5]}")
print(json.dumps({"verified_episodes": len(selected), "missing": 0, "invalid": 0}))
PY
}

verify_cache "$FAST_MANIFEST"

find "$CACHE" -type f -name '*.tmp.npy' -delete

while [[ ! -f "$LIGHT_RESULT/strict_selection.json" || ! -f "$LIGHT_RESULT/adapter_selected.pt" ]]; do
  sleep 30
done

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/train_eiwam_arx5.py \
  --manifest "$FAST_MANIFEST" --base-checkpoint "$BASE" \
  --initial-adapter-checkpoint "$LIGHT_RESULT/adapter_selected.pt" \
  --output-dir "$FAST_RESULT" \
  --feature-cache-root "$CACHE" --train-tasks "${ALL_TASKS[@]}" \
  --state-mode calibrated-derived \
  --sampling-mode task-robot-balanced \
  --steps 4000 --batch-size 64 --workers 4 --learning-rate 1e-4 \
  --eval-every 250 --val-batches 48 --max-val-windows 6144 --flow-steps 12 \
  --anchor-weight 1.0 --flow-loss-weight 0.25 --anchor-loss-weight 2.0 \
  --first-step-loss-weight 4.0 \
  > /tmp/eiwam_fastlane_train.log 2>&1

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
  --manifest "$FAST_MANIFEST" --base-checkpoint "$BASE" \
  --adapter-checkpoint "$FAST_RESULT/adapter_best_firststep.pt" \
  --feature-cache-root "$CACHE" --split val --tasks "${ALL_TASKS[@]}" \
  --anchor-weights 1.0 --state-mode calibrated-derived \
  --batch-size 64 --workers 4 --max-windows 6144 \
  --joint-thresholds 0.03 0.05 0.08 0.10 \
  --gripper-thresholds 0.0005 0.001 0.002 \
  --output "$FAST_RESULT/strict_val.json" \
  > /tmp/eiwam_fastlane_eval.log 2>&1

# Continue automatically from the fast-lane winner to the complete four-task corpus.
run_cache_group "$MANIFEST" 0 1 2 3 4 5
run_cache_group "$MANIFEST" 6 7
verify_cache "$MANIFEST"

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/train_eiwam_arx5.py \
  --manifest "$MANIFEST" --base-checkpoint "$BASE" \
  --initial-adapter-checkpoint "$FAST_RESULT/adapter_best_firststep.pt" \
  --output-dir "$ALL_RESULT" \
  --feature-cache-root "$CACHE" --train-tasks "${ALL_TASKS[@]}" \
  --state-mode calibrated-derived --sampling-mode task-robot-balanced \
  --steps 6000 --batch-size 64 --workers 4 --learning-rate 1e-4 \
  --eval-every 250 --val-batches 64 --max-val-windows 8192 --flow-steps 12 \
  --anchor-weight 1.0 --flow-loss-weight 0.25 --anchor-loss-weight 2.0 \
  --first-step-loss-weight 4.0 \
  > /tmp/eiwam_all_tasks_train.log 2>&1

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
  --manifest "$MANIFEST" --base-checkpoint "$BASE" \
  --adapter-checkpoint "$ALL_RESULT/adapter_best_firststep.pt" \
  --feature-cache-root "$CACHE" --split val --tasks "${ALL_TASKS[@]}" \
  --anchor-weights 1.0 --state-mode calibrated-derived \
  --batch-size 64 --workers 4 --max-windows 8192 \
  --joint-thresholds 0.03 0.05 0.08 0.10 \
  --gripper-thresholds 0.0005 0.001 0.002 \
  --output "$ALL_RESULT/strict_val.json" \
  > /tmp/eiwam_all_tasks_eval.log 2>&1

#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
FAST_SELECTION=results/phase54_eiwam_arx5_fastlane_sweep_selection
LIGHT_SPECIALIST=results/phase53_eiwam_light_full_firststep_s3000/adapter_selected.pt
OUTPUT=results/phase54_eiwam_arx5_all_tasks_firststep_s6000
TASKS=(turn_on_the_light_switch hang_the_cup press_the_button wipe_the_table)
NAMES=(
  phase54_eiwam_arx5_all_tasks_firststep_s6000
  phase54_eiwam_arx5_all_tasks_lr1e4_fs8_s6000
  phase54_eiwam_arx5_all_tasks_lr2e4_fs6_s6000
  phase54_eiwam_arx5_all_tasks_lr5e5_fs8_s6000
  phase54_eiwam_arx5_all_tasks_hardfocus_lr1e4_fs8_s6000
  phase54_eiwam_arx5_all_tasks_from_light_lr1e4_fs8_s6000
)
LRS=(1e-4 1e-4 2e-4 5e-5 1e-4 1e-4)
FIRST_STEP_WEIGHTS=(4.0 8.0 6.0 8.0 8.0 8.0)
HARD_FOCUS=(0 0 0 0 1 0)
FROM_LIGHT=(0 0 0 0 0 1)

while [[ ! -f "$FAST_SELECTION/strict_selection.json" || \
         ! -f "$FAST_SELECTION/adapter_selected.pt" ]]; do
  sleep 30
done

# Complete and verify the full-corpus cache before the definitive training run.
# An eager cache-prefetch supervisor may already be filling the same atomic
# destinations while the fast-lane sweep runs.  Wait for it to leave before
# launching the idempotent shard pass below, so temporary filenames never race.
while pgrep -f "precompute_arx5_visual_features.py.*robochallenge_arx5_eiwam_v1.json" >/dev/null; do
  sleep 30
done
pids=()
for shard in 0 1 2 3 4 5 6 7; do
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 "$PYTHON" \
    scripts/precompute_arx5_visual_features.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" --output-root "$CACHE" \
    --tasks hang_the_cup press_the_button wipe_the_table --splits train val \
    --batch-size 256 --num-shards 8 --shard-index "$shard" \
    > "/tmp/eiwam_full_cache_${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

env PYTHONPATH=src CACHE_ROOT="$CACHE" MANIFEST_PATH="$MANIFEST" \
  "$PYTHON" - <<'PY'
import json
import os
from pathlib import Path

import numpy as np

manifest = json.loads(Path(os.environ["MANIFEST_PATH"]).read_text())
root = Path(os.environ["CACHE_ROOT"])
rows = [row for row in manifest["episodes"] if row["split"] in {"train", "val"}]
interval = int(manifest["temporal_contract"]["frame_interval"])
for row in rows:
    path = root / row["task"] / f"{row['episode_name']}.npy"
    value = np.load(path, mmap_mode="r")
    expected = ((int(row["frames"]) + interval - 1) // interval, 3, 776)
    if value.shape != expected or value.dtype != np.float16:
        raise RuntimeError(f"invalid cache {path}: {value.shape} {value.dtype}")
print(json.dumps({"verified_episodes": len(rows), "missing": 0, "invalid": 0}))
PY

run_variant() {
  local name="$1"
  local learning_rate="$2"
  local first_step_weight="$3"
  local hard_focus="$4"
  local from_light="$5"
  local output="results/${name}"
  local log="/tmp/${name}_train.log"
  local initial="$FAST_SELECTION/adapter_selected.pt"
  local extra=()
  if [[ "$from_light" == 1 ]]; then
    initial="$LIGHT_SPECIALIST"
  fi
  if [[ "$hard_focus" == 1 ]]; then
    extra+=(
      --task-sampling-multiplier hang_the_cup=2.0
      --task-sampling-multiplier wipe_the_table=2.0
    )
  fi
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 "$PYTHON" scripts/train_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --initial-adapter-checkpoint "$initial" \
    --output-dir "$output" --feature-cache-root "$CACHE" \
    --train-tasks "${TASKS[@]}" --state-mode calibrated-derived \
    --sampling-mode task-robot-balanced "${extra[@]}" \
    --steps 6000 --batch-size 64 --workers 0 --cpu-threads 2 \
    --learning-rate "$learning_rate" --eval-every 750 --val-batches 24 \
    --max-val-windows 3072 --flow-steps 12 --anchor-weight 1.0 \
    --flow-loss-weight 0.25 --anchor-loss-weight 2.0 \
    --first-step-loss-weight "$first_step_weight" \
    > "$log" 2>&1 &
  train_pids+=("$!")
}

train_pids=()
for index in "${!NAMES[@]}"; do
  run_variant "${NAMES[$index]}" "${LRS[$index]}" \
    "${FIRST_STEP_WEIGHTS[$index]}" "${HARD_FOCUS[$index]}" \
    "${FROM_LIGHT[$index]}"
  sleep 2
done

status=0
for pid in "${train_pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
if [[ "$status" != 0 ]]; then
  echo "one or more full-corpus training variants failed" >&2
  exit "$status"
fi

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
  --manifest "$MANIFEST" --base-checkpoint "$BASE" \
  --adapter-checkpoint "$OUTPUT/adapter_best_firststep.pt" \
  --feature-cache-root "$CACHE" --split val --tasks "${TASKS[@]}" \
  --anchor-weights 1.0 --state-mode calibrated-derived \
  --batch-size 64 --workers 0 --max-windows 8192 \
  --joint-thresholds 0.03 0.05 0.08 0.10 \
  --gripper-thresholds 0.0005 0.001 0.002 \
  --output "$OUTPUT/strict_val.json" \
  > /tmp/eiwam_all_tasks_eval.log 2>&1

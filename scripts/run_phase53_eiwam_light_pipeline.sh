#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASK=turn_on_the_light_switch

run_group() {
  local pids=()
  local shard
  for shard in "$@"; do
    env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
      scripts/precompute_arx5_visual_features.py \
      --manifest "$MANIFEST" --base-checkpoint "$BASE" --output-root "$CACHE" \
      --tasks "$TASK" --splits train val --batch-size 256 \
      --num-shards 8 --shard-index "$shard" \
      > "/tmp/eiwam_cache_light_${shard}.log" 2>&1 &
    pids+=("$!")
  done
  local pid
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
}

run_group 6 7

while pgrep -f "precompute_arx5_visual_features.py.*--tasks ${TASK}.*--splits train val" >/dev/null; do
  sleep 20
done

env PYTHONPATH=src CACHE_ROOT="$CACHE" MANIFEST_PATH="$MANIFEST" TASK_NAME="$TASK" \
  "$PYTHON" - <<'PY'
import json
import os
from pathlib import Path

import numpy as np

manifest = json.loads(Path(os.environ["MANIFEST_PATH"]).read_text())
task = os.environ["TASK_NAME"]
cache = Path(os.environ["CACHE_ROOT"]) / task
selected = [
    row for row in manifest["episodes"]
    if row["task"] == task and row["split"] in {"train", "val"}
]
interval = int(manifest["temporal_contract"]["frame_interval"])
missing = []
invalid = []
for row in selected:
    path = cache / f"{row['episode_name']}.npy"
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

find "$CACHE/$TASK" -type f -name '*.tmp.npy' -delete

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/train_eiwam_arx5.py \
  --manifest "$MANIFEST" --base-checkpoint "$BASE" \
  --initial-adapter-checkpoint results/phase53_eiwam_light_firststep_s1000/adapter_best.pt \
  --output-dir results/phase53_eiwam_light_full_firststep_s3000 \
  --feature-cache-root "$CACHE" --train-tasks "$TASK" \
  --state-mode calibrated-derived \
  --sampling-mode task-robot-balanced \
  --steps 3000 --batch-size 64 --workers 4 --learning-rate 1e-4 \
  --eval-every 250 --val-batches 32 --max-val-windows 4096 --flow-steps 12 \
  --anchor-weight 1.0 --flow-loss-weight 0.25 --anchor-loss-weight 2.0 \
  --first-step-loss-weight 4.0 \
  > /tmp/eiwam_light_train.log 2>&1

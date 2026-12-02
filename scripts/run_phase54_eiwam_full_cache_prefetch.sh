#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache

pids=()
for shard in 0 1 2 3 4 5 6 7; do
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
    scripts/precompute_arx5_visual_features.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" --output-root "$CACHE" \
    --tasks hang_the_cup press_the_button wipe_the_table --splits train val \
    --batch-size 256 --num-shards 8 --shard-index "$shard" \
    > "/tmp/eiwam_full_cache_prefetch_${shard}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"

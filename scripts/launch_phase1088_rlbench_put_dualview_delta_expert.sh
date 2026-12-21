#!/usr/bin/env bash
set -euo pipefail

root=/root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
script="$root/scripts/train_phase1088_rlbench_put_dualview_delta_expert.py"
manifest="$root/manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
features="$root/data/rlbench_mt15_feature_cache"
output="$root/results/phase1088_rlbench_put_dualview_delta_expert"

mkdir -p "$output/seed_20260929" "$output/seed_20260930"
echo "$$" > "$output/master.pid"

CUDA_VISIBLE_DEVICES="" "$python" "$script" \
  --manifest "$manifest" \
  --feature-cache-root "$features" \
  --output-dir "$output/seed_20260929" \
  --steps 800 --batch-size 256 --stride 2 --threads 16 --seed 20260929 \
  > "$output/seed_20260929/train.log" 2>&1 &
first=$!

CUDA_VISIBLE_DEVICES="" "$python" "$script" \
  --manifest "$manifest" \
  --feature-cache-root "$features" \
  --output-dir "$output/seed_20260930" \
  --steps 800 --batch-size 256 --stride 2 --threads 16 --seed 20260930 \
  > "$output/seed_20260930/train.log" 2>&1 &
second=$!

wait "$first"
wait "$second"

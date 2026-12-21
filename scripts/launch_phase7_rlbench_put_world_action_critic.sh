#!/usr/bin/env bash
set -euo pipefail

root=/root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
adapter="$root/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
output="$root/results/phase1087_rlbench_put_world_action_critic"

mkdir -p "$output/seed_20260929" "$output/seed_20260930"
echo "$$" > "$output/master.pid"

CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$root/src:$root/scripts" "$python" \
  "$root/scripts/train_phase707_rlbench_plug_action_critic.py" \
  --adapter "$adapter" \
  --out "$output/seed_20260929" \
  --task put_umbrella_in_umbrella_stand \
  --steps 1500 \
  --seed 20260929 \
  > "$output/seed_20260929/train.log" 2>&1 &
first=$!

CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$root/src:$root/scripts" "$python" \
  "$root/scripts/train_phase707_rlbench_plug_action_critic.py" \
  --adapter "$adapter" \
  --out "$output/seed_20260930" \
  --task put_umbrella_in_umbrella_stand \
  --steps 1500 \
  --seed 20260930 \
  > "$output/seed_20260930/train.log" 2>&1 &
second=$!

wait "$first"
wait "$second"

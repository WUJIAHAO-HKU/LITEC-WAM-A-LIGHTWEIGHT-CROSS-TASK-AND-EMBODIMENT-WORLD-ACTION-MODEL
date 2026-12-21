#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
script="scripts/run_phase1049_rlbench_slide_seed79_replication.py"
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
pids=()

for replica in 0 1 2; do
  out="results/phase1049_rlbench_slide_seed79_replica${replica}"
  port=$((48261 + replica))
  display=$((32111 + replica))
  /root/miniconda3/envs/libero/bin/python -u "$script" \
    --adapter "$adapter" \
    --out "$out" \
    --parallel 1 \
    --port-base "$port" \
    --display-base "$display" \
    > "results/phase1049_replica${replica}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"

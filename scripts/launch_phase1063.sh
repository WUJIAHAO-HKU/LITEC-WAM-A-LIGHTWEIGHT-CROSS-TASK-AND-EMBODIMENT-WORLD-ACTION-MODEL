#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
script="scripts/run_phase1063_rlbench_unplug_rank_probe.py"
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
pids=()

for rank in 1 2 3; do
  out="results/phase1063_rlbench_unplug_rank${rank}"
  port=$((48510 + rank))
  display=$((32360 + rank))
  PHASE1063_RANK="$rank" \
    /root/miniconda3/envs/libero/bin/python -u "$script" \
      --adapter "$adapter" --out "$out" --parallel 1 \
      --port-base "$port" --display-base "$display" \
      > "results/phase1063_unplug_rank${rank}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"

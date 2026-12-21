#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
script="scripts/run_phase1056_rlbench_toilet_rank_probe.py"
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
pids=()
index=0

for task in toilet_seat_down toilet_seat_up; do
  for rank in 1 2 3; do
    out="results/phase1056_rlbench_${task}_rank${rank}"
    port=$((48401 + index))
    display=$((32251 + index))
    PHASE1056_TASK="$task" PHASE1056_RANK="$rank" \
      /root/miniconda3/envs/libero/bin/python -u "$script" \
        --adapter "$adapter" --out "$out" --parallel 1 \
        --port-base "$port" --display-base "$display" \
        > "results/phase1056_${task}_rank${rank}.log" 2>&1 &
    pids+=("$!")
    index=$((index + 1))
  done
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"

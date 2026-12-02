#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
script="scripts/run_phase1057_rlbench_grasp_rank_probe.py"
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
pids=()
index=0

for task in pick_and_lift take_umbrella_out_of_umbrella_stand; do
  for rank in 1 2 3; do
    out="results/phase1057_rlbench_${task}_rank${rank}"
    port=$((48421 + index))
    display=$((32271 + index))
    PHASE1057_TASK="$task" PHASE1057_RANK="$rank" \
      /root/miniconda3/envs/libero/bin/python -u "$script" \
        --adapter "$adapter" --out "$out" --parallel 1 \
        --port-base "$port" --display-base "$display" \
        > "results/phase1057_${task}_rank${rank}.log" 2>&1 &
    pids+=("$!")
    index=$((index + 1))
  done
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"

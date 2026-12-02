#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
script="scripts/run_phase1053_rlbench_open_microwave23_margin_probe.py"
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
extensions=(0.040 0.080 0.120)
pids=()

for index in 0 1 2; do
  extension="${extensions[$index]}"
  out="results/phase1054_rlbench_open_microwave23_margin_${extension}"
  port=$((48361 + index))
  display=$((32211 + index))
  PHASE1053_EXTENSION="$extension" \
    /root/miniconda3/envs/libero/bin/python -u "$script" \
      --adapter "$adapter" --out "$out" --parallel 1 \
      --port-base "$port" --display-base "$display" \
      > "results/phase1054_margin_${extension}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"

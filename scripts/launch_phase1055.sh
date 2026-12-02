#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
script="scripts/run_phase1055_rlbench_toilet_route_margin_probe.py"
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
tasks=(toilet_seat_down toilet_seat_down toilet_seat_down toilet_seat_up toilet_seat_up toilet_seat_up)
routes=(49 49 49 8 8 8)
extensions=(0.010 0.020 0.040 0.010 0.020 0.040)
pids=()

for index in 0 1 2 3 4 5; do
  task="${tasks[$index]}"
  route="${routes[$index]}"
  extension="${extensions[$index]}"
  out="results/phase1055_rlbench_${task}_route${route}_margin_${extension}"
  port=$((48381 + index))
  display=$((32231 + index))
  PHASE1055_TASK="$task" PHASE1055_SEED=730079 \
    PHASE1055_ROUTE="$route" PHASE1055_EXTENSION="$extension" \
    /root/miniconda3/envs/libero/bin/python -u "$script" \
      --adapter "$adapter" --out "$out" --parallel 1 \
      --port-base "$port" --display-base "$display" \
      > "results/phase1055_${task}_${extension}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"

#!/usr/bin/env bash
set -euo pipefail

root=/root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
template="$root/scripts/run_phase214_initial_object_rgbd_debug.py"
pids=()

for offset in $(seq 0 9); do
  seed=$((730070 + offset))
  port=$((23500 + offset))
  display=$((1630 + offset))
  output="phase215_rlbench_train_initial_measurement_seed${seed}"
  runner="$root/scripts/run_phase215_initial_measurement_seed${seed}.py"
  cp "$template" "$runner"
  sed -i \
    -e "s/phase214_rlbench_initial_object_rgbd_debug/${output}/g" \
    -e "s/SEEDS = (730072, 730082)/SEEDS = (${seed},)/g" \
    -e "s/COLLECTORS = (1921, 1922)/COLLECTORS = ()/g" \
    -e "s/23400 + slot/${port} + slot/g" \
    -e "s/1620 + slot/${display} + slot/g" \
    -e "s/phase214-initial-object-rgbd-debug/phase215-initial-measurement-seed${seed}/g" \
    "$runner"
  mkdir -p "$root/results/$output"
  PYTHONPATH="$root/src" "$python" -u "$runner" \
    >"$root/results/$output/launcher.log" 2>&1 &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=$((failed + 1))
  fi
done

for offset in $(seq 0 9); do
  seed=$((730070 + offset))
  output="phase215_rlbench_train_initial_measurement_seed${seed}"
  policy="$root/results/$output/aligned_l4_s040/policy_logs/port_$((23500 + offset)).log"
  eval_log="$root/results/$output/aligned_l4_s040/trainheldout/plug_charger_in_power_supply_seed${seed}/evaluator.log"
  echo "seed=$seed"
  grep "trainheldout-initial-object-debug" "$eval_log" || true
  grep "plug visible geometry" "$policy" || true
done
exit "$failed"

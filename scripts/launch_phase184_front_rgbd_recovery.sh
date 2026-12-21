#!/usr/bin/env bash
set -euo pipefail

root=/root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
template="$root/scripts/run_phase182_unified_l4_paired_confirmation.py"
collectors=(1921 1922)
seeds=(730082 730084 730085 730086)

resume_collectors() {
  for pid in "${collectors[@]}"; do
    if ps -p "$pid" -o cmd= 2>/dev/null | grep -q collect_phase125_rlbench_rgbd.py; then
      kill -CONT "$pid" || true
    fi
  done
}
trap resume_collectors EXIT

for pid in "${collectors[@]}"; do
  if ps -p "$pid" -o cmd= 2>/dev/null | grep -q collect_phase125_rlbench_rgbd.py; then
    kill -STOP "$pid"
  fi
done

pids=()
for offset in "${!seeds[@]}"; do
  seed="${seeds[$offset]}"
  port=$((20100 + offset))
  display=$((1280 + offset))
  runner="$root/scripts/run_phase184_seed${seed}_front_rgbd_recovery.py"
  output="phase184_rlbench_seed${seed}_front_rgbd_recovery"
  cp "$template" "$runner"
  sed -i \
    -e "s/phase182_rlbench_unified_l4_paired_confirmation/${output}/g" \
    -e "s/SEEDS = (730080, 730081)/SEEDS = (${seed},)/g" \
    -e "s/COLLECTORS = (1919, 1920, 1921, 1922, 1923)/COLLECTORS = ()/g" \
    -e "s/19700 + slot/${port} + slot/g" \
    -e "s/1240 + slot/${display} + slot/g" \
    -e "s/phase182-unified-l4-paired-confirmation/phase184-seed${seed}-front-rgbd-recovery/g" \
    -e "s/unified L4 paired confirmation with grasp-frame-aware in-place release/front RGB-D observation-triggered regrasp confirmation/g" \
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

for seed in "${seeds[@]}"; do
  summary="$root/results/phase184_rlbench_seed${seed}_front_rgbd_recovery/summary.json"
  if [[ -f "$summary" ]]; then
    "$python" -c 'import json,sys; d=json.load(open(sys.argv[1])); c=next(iter(d["configs"].values())); print(sys.argv[1], c["successes"], c["trials"], c["errors"], c["steps"])' "$summary"
  else
    echo "$summary MISSING"
    failed=$((failed + 1))
  fi
done
exit "$failed"

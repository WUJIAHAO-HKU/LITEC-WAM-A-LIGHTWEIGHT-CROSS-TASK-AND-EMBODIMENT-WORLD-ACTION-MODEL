#!/usr/bin/env bash
set -euo pipefail

root=/root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
template="$root/scripts/run_phase182_unified_l4_paired_confirmation.py"
collectors=(1921 1922)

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
for rank in $(seq 0 7); do
  port=$((21300 + rank))
  display=$((1400 + rank))
  runner="$root/scripts/run_phase197_seed82_route_rank${rank}.py"
  output="phase197_rlbench_seed82_route_rank${rank}"
  cp "$template" "$runner"
  sed -i \
    -e "s/phase182_rlbench_unified_l4_paired_confirmation/${output}/g" \
    -e "s/SEEDS = (730080, 730081)/SEEDS = (730082,)/g" \
    -e "s/COLLECTORS = (1919, 1920, 1921, 1922, 1923)/COLLECTORS = ()/g" \
    -e "s/19700 + slot/${port} + slot/g" \
    -e "s/1240 + slot/${display} + slot/g" \
    -e 's/"--seed-base", str(seed), "--max-steps", "400"/"--seed-base", str(seed), "--max-steps", "120"/g' \
    -e "/\"--trajectory-route-max-rotation\", \"0.20\",/a\        \"--trajectory-route-plug-route-rank\", \"${rank}\"," \
    -e "s/phase182-unified-l4-paired-confirmation/phase197-seed82-route-rank${rank}/g" \
    -e "s/unified L4 paired confirmation with grasp-frame-aware in-place release/seed82 broad observation route rank ${rank}/g" \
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

for rank in $(seq 0 7); do
  root_result="$root/results/phase197_rlbench_seed82_route_rank${rank}"
  summary="$root_result/summary.json"
  route=$(grep -h "selected train-only episodic route" "$root_result"/aligned_l4_s040/policy_logs/*.log 2>/dev/null | sed -n 's/.*episode=\([^ ]*\).*/\1/p' | head -1)
  if [[ -f "$summary" ]]; then
    "$python" -c 'import json,sys; d=json.load(open(sys.argv[1])); c=next(iter(d["configs"].values())); print(sys.argv[2], sys.argv[3], c["successes"], c["trials"], c["errors"], c["steps"])' "$summary" "$rank" "$route"
  else
    echo "$rank $route MISSING"
    failed=$((failed + 1))
  fi
done
exit "$failed"

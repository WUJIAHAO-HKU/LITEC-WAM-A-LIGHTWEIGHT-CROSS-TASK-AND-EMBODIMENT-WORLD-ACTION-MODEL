#!/usr/bin/env bash
set -euo pipefail

root=/root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
template="$root/scripts/run_phase182_unified_l4_paired_confirmation.py"
collectors=(1921 1922)
names=(xm10 xp10 ym10 yp10 xm10ym10 xm10yp10 xp10ym10 xp10yp10)
dx=(-0.010 0.010 0.000 0.000 -0.010 -0.010 0.010 0.010)
dy=(0.000 0.000 -0.010 0.010 -0.010 0.010 -0.010 0.010)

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
for offset in "${!names[@]}"; do
  name="${names[$offset]}"
  port=$((21100 + offset))
  display=$((1380 + offset))
  runner="$root/scripts/run_phase195_seed82_${name}.py"
  output="phase195_rlbench_seed82_${name}"
  cp "$template" "$runner"
  sed -i \
    -e "s/phase182_rlbench_unified_l4_paired_confirmation/${output}/g" \
    -e "s/SEEDS = (730080, 730081)/SEEDS = (730082,)/g" \
    -e "s/COLLECTORS = (1919, 1920, 1921, 1922, 1923)/COLLECTORS = ()/g" \
    -e "s/19700 + slot/${port} + slot/g" \
    -e "s/1240 + slot/${display} + slot/g" \
    -e 's/"--seed-base", str(seed), "--max-steps", "400"/"--seed-base", str(seed), "--max-steps", "120"/g' \
    -e "/\"--trajectory-route-max-rotation\", \"0.20\",/a\        \"--trajectory-route-plug-endpoint-delta\", \"${dx[$offset]}\", \"${dy[$offset]}\", \"0.000\"," \
    -e "s/phase182-unified-l4-paired-confirmation/phase195-seed82-${name}/g" \
    -e "s/unified L4 paired confirmation with grasp-frame-aware in-place release/seed82 endpoint grid ${name}/g" \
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

for offset in "${!names[@]}"; do
  name="${names[$offset]}"
  summary="$root/results/phase195_rlbench_seed82_${name}/summary.json"
  if [[ -f "$summary" ]]; then
    "$python" -c 'import json,sys; d=json.load(open(sys.argv[1])); c=next(iter(d["configs"].values())); print(sys.argv[2], sys.argv[3], c["successes"], c["trials"], c["errors"], c["steps"])' "$summary" "${dx[$offset]}" "${dy[$offset]}"
  else
    echo "$name MISSING"
    failed=$((failed + 1))
  fi
done
exit "$failed"

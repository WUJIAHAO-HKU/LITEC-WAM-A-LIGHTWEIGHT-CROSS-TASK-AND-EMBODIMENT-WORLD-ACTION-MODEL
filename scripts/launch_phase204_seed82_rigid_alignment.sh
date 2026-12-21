#!/usr/bin/env bash
set -euo pipefail

root=/root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
template="$root/scripts/run_phase182_unified_l4_paired_confirmation.py"
collectors=(1921 1922)
names=(rigid zdeep2 zdeep4)
dx=(0.0020 0.0020 0.0020)
dy=(-0.0105 -0.0105 -0.0105)
dz=(-0.0064 -0.0084 -0.0104)
rr=(-0.0141 -0.0141 -0.0141)
rp=(-0.4120 -0.4120 -0.4120)
ry=(0.0028 0.0028 0.0028)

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
  port=$((22000 + offset))
  display=$((1470 + offset))
  runner="$root/scripts/run_phase204_seed82_${name}.py"
  output="phase204_rlbench_seed82_${name}"
  cp "$template" "$runner"
  sed -i \
    -e "s/phase182_rlbench_unified_l4_paired_confirmation/${output}/g" \
    -e "s/SEEDS = (730080, 730081)/SEEDS = (730082,)/g" \
    -e "s/COLLECTORS = (1919, 1920, 1921, 1922, 1923)/COLLECTORS = ()/g" \
    -e "s/19700 + slot/${port} + slot/g" \
    -e "s/1240 + slot/${display} + slot/g" \
    -e 's/"--seed-base", str(seed), "--max-steps", "400"/"--seed-base", str(seed), "--max-steps", "120"/g' \
    -e "/\"--trajectory-route-max-rotation\", \"0.20\",/a\        \"--trajectory-route-plug-endpoint-delta\", \"${dx[$offset]}\", \"${dy[$offset]}\", \"${dz[$offset]}\",\n        \"--trajectory-route-plug-endpoint-rpy-delta\", \"${rr[$offset]}\", \"${rp[$offset]}\", \"${ry[$offset]}\"," \
    -e "s/phase182-unified-l4-paired-confirmation/phase204-seed82-${name}/g" \
    -e "s/unified L4 paired confirmation with grasp-frame-aware in-place release/trainheldout rigid two-point alignment ${name}/g" \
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
  summary="$root/results/phase204_rlbench_seed82_${name}/summary.json"
  if [[ -f "$summary" ]]; then
    "$python" -c 'import json,sys; d=json.load(open(sys.argv[1])); c=next(iter(d["configs"].values())); print(sys.argv[2:], c["successes"], c["trials"], c["errors"], c["steps"])' "$summary" "$name" "${dx[$offset]}" "${dy[$offset]}" "${dz[$offset]}" "${rr[$offset]}" "${rp[$offset]}" "${ry[$offset]}"
  else
    echo "$name MISSING"
    failed=$((failed + 1))
  fi
done
exit "$failed"

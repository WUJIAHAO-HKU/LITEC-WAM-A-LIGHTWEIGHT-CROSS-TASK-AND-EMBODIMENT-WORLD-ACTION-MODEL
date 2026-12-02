#!/usr/bin/env bash
set -euo pipefail

root=/root/blockdata/SparseRoute-WAM-Paper
python=/root/miniconda3/envs/libero/bin/python
template="$root/scripts/run_phase182_unified_l4_paired_confirmation.py"
seeds=(730072 730073 730079)
pids=()

for offset in "${!seeds[@]}"; do
  seed="${seeds[$offset]}"
  port=$((24500 + offset))
  display=$((1730 + offset))
  output="phase216_rlbench_train_pregrasp_tracking_seed${seed}"
  runner="$root/scripts/run_phase216_pregrasp_tracking_seed${seed}.py"
  cp "$template" "$runner"
  sed -i \
    -e "s/phase182_rlbench_unified_l4_paired_confirmation/${output}/g" \
    -e "s/SEEDS = (730080, 730081)/SEEDS = (${seed},)/g" \
    -e "s/COLLECTORS = (1919, 1920, 1921, 1922, 1923)/COLLECTORS = ()/g" \
    -e "s/19700 + slot/${port} + slot/g" \
    -e "s/1240 + slot/${display} + slot/g" \
    -e 's/"--seed-base", str(seed), "--max-steps", "400"/"--seed-base", str(seed), "--max-steps", "120"/g' \
    -e 's/destination \/ "trainheldout"/destination \/ "train"/g' \
    -e 's/(OUT \/ name \/ "trainheldout")/(OUT \/ name \/ "train")/g' \
    -e "s/phase182-unified-l4-paired-confirmation/phase216-train-pregrasp-tracking-seed${seed}/g" \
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
  output="phase216_rlbench_train_pregrasp_tracking_seed${seed}"
  summary="$root/results/$output/summary.json"
  "$python" -c 'import json,sys; d=json.load(open(sys.argv[1])); c=next(iter(d["configs"].values())); print(sys.argv[2], c["successes"], c["trials"], c["errors"], c["steps"])' "$summary" "$seed"
  grep -h "observation-tracked plug grasp" "$root/results/$output"/*/policy_logs/*.log || true
done
exit "$failed"

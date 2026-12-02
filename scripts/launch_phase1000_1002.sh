#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

for spec in \
  "1000 rank3 45747 29657" \
  "1001 rank4 45757 29667" \
  "1002 rank5 45767 29677"
do
  read -r phase rank port display <<<"$spec"
  /root/miniconda3/envs/libero/bin/python -u \
    "scripts/run_phase${phase}_rlbench_slide52_${rank}_probe.py" \
    --adapter "$adapter" \
    --out "results/phase${phase}_rlbench_slide52_${rank}_probe" \
    --parallel 1 --port-base "$port" --display-base "$display" \
    > "results/phase${phase}_launcher.log" 2>&1 &
done
wait

#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

pids=()
for rank in 4 5 6 7; do
  out="results/phase1067_rlbench_plug_route51_rank${rank}_probe"
  PHASE1067_RANK="$rank" /root/miniconda3/envs/libero/bin/python -u \
    scripts/run_phase1067_rlbench_plug_route51_rank_probe.py \
    --adapter "$adapter" --out "$out" --parallel 1 \
    --port-base "$((48700 + rank * 10))" --display-base "$((32500 + rank))" \
    > "results/phase1067_rank${rank}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"

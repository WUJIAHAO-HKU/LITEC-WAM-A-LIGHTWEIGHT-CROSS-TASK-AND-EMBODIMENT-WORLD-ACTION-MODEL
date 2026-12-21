#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

pids=()
for rank in 1 2 3; do
  out="results/phase1066b_rlbench_plug_route51_rank${rank}_probe"
  PHASE1066_RANK="$rank" /root/miniconda3/envs/libero/bin/python -u \
    scripts/run_phase1066_rlbench_plug_route51_rank_probe.py \
    --adapter "$adapter" --out "$out" --parallel 1 \
    --port-base "$((48600 + rank * 10))" --display-base "$((32400 + rank))" \
    > "results/phase1066b_rank${rank}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"

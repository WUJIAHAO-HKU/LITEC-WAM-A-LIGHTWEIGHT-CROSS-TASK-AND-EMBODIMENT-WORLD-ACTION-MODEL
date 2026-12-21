#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
while [[ ! -f results/phase1090_rlbench_put_dualview_delta_seed79/summary.json ]]; do
  sleep 15
done
PYTHONPATH=scripts /root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1091_rlbench_put_endpoint_bound_failed_pair.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out results/phase1091_rlbench_put_endpoint_bound_failed_pair \
  --parallel 1 --port-base 19091 --display-base 91 \
  > results/phase1091_rlbench_put_endpoint_bound_failed_pair.console.log 2>&1

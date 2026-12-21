#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase978_rlbench_strict_composite_v30_endpoint_timeout120"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase978_rlbench_strict_composite_v30_endpoint_timeout120.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$out" \
  --parallel 8 \
  --port-base 46000 \
  --display-base 29600

/root/miniconda3/envs/libero/bin/python \
  scripts/compare_phase978_strict_composite_v30.py

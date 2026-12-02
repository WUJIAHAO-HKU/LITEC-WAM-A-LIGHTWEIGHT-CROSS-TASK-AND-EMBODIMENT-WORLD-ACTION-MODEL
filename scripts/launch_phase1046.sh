#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1046_rlbench_strict_mixed_fixed_v31"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1046_rlbench_strict_mixed_fixed_v31.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$out" \
  --parallel 8 \
  --port-base 48141 \
  --display-base 32051

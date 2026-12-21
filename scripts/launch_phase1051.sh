#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1051_rlbench_strict_mixed_fixed_v32"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1051_rlbench_strict_mixed_fixed_v32.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$out" \
  --parallel 8 \
  --port-base 48301 \
  --display-base 32151

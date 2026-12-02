#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1043_rlbench_slide_sparse_branch_fixed8"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1043_rlbench_slide_sparse_branch_fixed8.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$out" \
  --parallel 4 \
  --port-base 48081 \
  --display-base 31991

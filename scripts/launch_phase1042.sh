#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1042_rlbench_slide_sparse_branch_pair"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1042_rlbench_slide_sparse_branch_pair.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$out" \
  --parallel 2 \
  --port-base 48071 \
  --display-base 31981

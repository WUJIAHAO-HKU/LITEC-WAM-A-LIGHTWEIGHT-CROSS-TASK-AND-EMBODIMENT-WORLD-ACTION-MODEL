#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1064_rlbench_unplug_sparse_rank1_gate8"
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1064_rlbench_unplug_sparse_rank1_gate8.py \
  --adapter "$adapter" --out "$out" --parallel 3 \
  --port-base 48520 --display-base 32370 \
  > results/phase1064_unplug_sparse_rank1_gate8.log 2>&1

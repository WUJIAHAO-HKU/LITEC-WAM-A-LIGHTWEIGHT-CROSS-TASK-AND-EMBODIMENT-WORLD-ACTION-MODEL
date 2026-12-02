#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1060_rlbench_open_microwave_sparse_rank2_gate8"
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1060_rlbench_open_microwave_sparse_rank2_gate8.py \
  --adapter "$adapter" --out "$out" --parallel 4 \
  --port-base 48460 --display-base 32310 \
  > results/phase1060_open_microwave_sparse_rank2_gate8.log 2>&1

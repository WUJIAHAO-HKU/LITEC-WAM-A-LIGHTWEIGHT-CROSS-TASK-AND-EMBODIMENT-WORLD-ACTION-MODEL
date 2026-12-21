#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1059_rlbench_open_microwave_sparse_rank2_replication"
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1059_rlbench_open_microwave_sparse_rank2_gate.py \
  --adapter "$adapter" --out "$out" --parallel 1 \
  --port-base 48459 --display-base 32309 \
  > results/phase1059_open_microwave_sparse_rank2.log 2>&1

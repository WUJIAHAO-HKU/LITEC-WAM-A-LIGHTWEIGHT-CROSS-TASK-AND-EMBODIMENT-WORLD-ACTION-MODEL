#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1050_rlbench_open_fridge_forward_ridge_arc_gate"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1050_rlbench_open_fridge_forward_ridge_arc_gate.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$out" \
  --parallel 8 \
  --port-base 48281 \
  --display-base 32131

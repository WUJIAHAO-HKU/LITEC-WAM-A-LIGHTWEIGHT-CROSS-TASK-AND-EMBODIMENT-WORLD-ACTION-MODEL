#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
/root/miniconda3/envs/libero/bin/python -u scripts/run_phase1031_rlbench_slide9_terminal_trace.py \
  --adapter "$adapter" \
  --out results/phase1031_rlbench_slide9_terminal_trace \
  --parallel 1 \
  --port-base 47953 \
  --display-base 31863

#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
/root/miniconda3/envs/libero/bin/python -u scripts/run_phase1032_rlbench_slide9_terminal_priority_probe.py \
  --adapter "$adapter" \
  --out results/phase1032_rlbench_slide9_terminal_priority_probe \
  --parallel 1 \
  --port-base 47965 \
  --display-base 31875

#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
/root/miniconda3/envs/libero/bin/python -u scripts/run_phase1030_rlbench_slide9_terminal_reference_probe.py \
  --adapter "$adapter" \
  --out results/phase1030_rlbench_slide9_terminal_reference_probe \
  --parallel 1 \
  --port-base 47941 \
  --display-base 31851

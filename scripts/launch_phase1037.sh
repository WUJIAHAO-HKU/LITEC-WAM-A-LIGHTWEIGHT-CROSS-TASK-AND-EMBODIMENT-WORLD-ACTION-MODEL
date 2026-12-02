#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
/root/miniconda3/envs/libero/bin/python -u scripts/run_phase1037_rlbench_slide9_se2_z25_probe.py \
  --adapter "$adapter" \
  --out results/phase1037_rlbench_slide9_se2_z25_probe \
  --parallel 1 \
  --port-base 48025 \
  --display-base 31935

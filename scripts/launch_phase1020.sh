#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1020_rlbench_slide52_dual_consistency_probe.py \
  --adapter "$adapter" \
  --out results/phase1020_rlbench_slide52_dual_consistency_probe \
  --parallel 1 --port-base 47117 --display-base 31027

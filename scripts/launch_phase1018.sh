#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1018_rlbench_slide52_exact_grasp_geometry_probe.py \
  --adapter "$adapter" \
  --out results/phase1018_rlbench_slide52_exact_grasp_geometry_probe \
  --parallel 1 --port-base 46917 --display-base 30827

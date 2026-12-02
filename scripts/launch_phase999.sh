#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase999_rlbench_slide52_rank2_observed_axis_probe.py \
  --adapter "$adapter" \
  --out results/phase999_rlbench_slide52_rank2_observed_axis_probe \
  --parallel 1 --port-base 45737 --display-base 29647

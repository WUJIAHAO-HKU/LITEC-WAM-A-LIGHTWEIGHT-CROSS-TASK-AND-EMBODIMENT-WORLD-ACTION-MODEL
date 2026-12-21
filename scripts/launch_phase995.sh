#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase995_rlbench_slide52_rank2_margin10_release80_probe.py \
  --adapter "$adapter" \
  --out results/phase995_rlbench_slide52_rank2_margin10_release80_probe \
  --parallel 1 --port-base 45697 --display-base 29607

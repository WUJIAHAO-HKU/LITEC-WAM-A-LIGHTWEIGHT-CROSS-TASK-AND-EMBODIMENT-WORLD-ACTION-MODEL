#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1039_rlbench_slide_latched_release_probe"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1039_rlbench_slide_latched_release_probe.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$out" \
  --parallel 1 \
  --port-base 48049 \
  --display-base 31959

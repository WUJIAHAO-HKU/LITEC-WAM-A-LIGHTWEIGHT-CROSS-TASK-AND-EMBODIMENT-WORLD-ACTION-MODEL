#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1040_rlbench_slide_release_spatial_probe"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1040_rlbench_slide_release_spatial_probe.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$out" \
  --parallel 1 \
  --port-base 48057 \
  --display-base 31967

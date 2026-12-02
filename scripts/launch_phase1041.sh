#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1041_rlbench_slide_release_spatial_fixed8"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1041_rlbench_slide_release_spatial_fixed8.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$out" \
  --parallel 4 \
  --port-base 48061 \
  --display-base 31971

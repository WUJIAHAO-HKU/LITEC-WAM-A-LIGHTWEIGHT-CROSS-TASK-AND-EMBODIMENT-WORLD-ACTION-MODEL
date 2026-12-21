#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1044_rlbench_strict_composite_v31_slide_se2"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1044_rlbench_strict_composite_v31_slide_se2.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$out" \
  --parallel 8 \
  --port-base 48101 \
  --display-base 32011

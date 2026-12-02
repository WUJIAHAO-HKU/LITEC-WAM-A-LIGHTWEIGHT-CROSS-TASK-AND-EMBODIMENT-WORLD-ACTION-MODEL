#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1061_rlbench_strict_composite_v32"
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1061_rlbench_strict_composite_v32.py \
  --adapter "$adapter" --out "$out" --parallel 6 \
  --port-base 48470 --display-base 32320 \
  > results/phase1061_rlbench_strict_composite_v32.log 2>&1

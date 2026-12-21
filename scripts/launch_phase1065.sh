#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1065_rlbench_strict_composite_v33"
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1065_rlbench_strict_composite_v33.py \
  --adapter "$adapter" --out "$out" --parallel 3 \
  --port-base 48530 --display-base 32380 \
  > results/phase1065_rlbench_strict_composite_v33.log 2>&1

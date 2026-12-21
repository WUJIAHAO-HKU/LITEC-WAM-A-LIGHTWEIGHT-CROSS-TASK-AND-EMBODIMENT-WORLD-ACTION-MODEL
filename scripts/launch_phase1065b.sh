#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1065b_rlbench_strict_composite_v33_resume"
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1065b_rlbench_strict_composite_v33_resume.py \
  --adapter "$adapter" --out "$out" --parallel 2 \
  --port-base 48540 --display-base 32390 \
  > results/phase1065b_rlbench_strict_composite_v33_resume.log 2>&1

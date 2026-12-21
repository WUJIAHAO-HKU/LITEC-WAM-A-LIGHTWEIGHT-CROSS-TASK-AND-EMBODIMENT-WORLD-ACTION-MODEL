#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1048_rlbench_slide_confirmed_release_gate"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1048_rlbench_slide_confirmed_release_gate.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$out" \
  --parallel 8 \
  --port-base 48181 \
  --display-base 32091

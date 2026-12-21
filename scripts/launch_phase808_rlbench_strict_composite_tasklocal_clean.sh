#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase808_rlbench_strict_composite_v23_tasklocal_clean"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

cd "$PAPER"
/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase808_rlbench_strict_composite_v23_tasklocal_clean.py \
  --adapter "$ADAPTER" --out "$OUT" --parallel 3 \
  --port-base 53200 --display-base 14200

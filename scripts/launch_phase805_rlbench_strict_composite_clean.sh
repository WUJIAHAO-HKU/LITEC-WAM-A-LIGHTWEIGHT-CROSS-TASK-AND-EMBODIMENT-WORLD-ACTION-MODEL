#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase805_rlbench_strict_composite_v23_endpoint_clean"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

cd "$PAPER"
mkdir -p "$OUT"
/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase805_rlbench_strict_composite_v23_endpoint_clean.py \
  --adapter "$ADAPTER" --out "$OUT" --parallel 3 \
  --port-base 52800 --display-base 13800

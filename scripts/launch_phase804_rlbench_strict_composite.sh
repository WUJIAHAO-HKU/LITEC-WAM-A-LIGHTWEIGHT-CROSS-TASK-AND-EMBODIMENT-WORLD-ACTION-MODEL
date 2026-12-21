#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase804_rlbench_strict_composite_v23_endpoint"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

cd "$PAPER"
mkdir -p "$OUT"
/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase804_rlbench_strict_composite_v23_endpoint.py \
  --adapter "$ADAPTER" --out "$OUT" --parallel 4 \
  --port-base 52400 --display-base 13400

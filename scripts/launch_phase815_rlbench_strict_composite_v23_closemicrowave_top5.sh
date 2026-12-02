#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase815_rlbench_strict_composite_v23_closemicrowave_top5"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

cd "$PAPER"
/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase815_rlbench_strict_composite_v23_closemicrowave_top5.py \
  --adapter "$ADAPTER" --out "$OUT" --parallel 4 \
  --port-base 54000 --display-base 15000

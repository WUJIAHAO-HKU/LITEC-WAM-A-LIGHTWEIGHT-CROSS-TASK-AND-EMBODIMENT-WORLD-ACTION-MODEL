#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase811_rlbench_plug_statebank_current_baseline"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

cd "$PAPER"
/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase811_rlbench_plug_statebank_current_baseline.py \
  --adapter "$ADAPTER" --out "$OUT" --parallel 2 \
  --port-base 53600 --display-base 14600

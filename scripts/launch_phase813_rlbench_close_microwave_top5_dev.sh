#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
ADAPTER="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
OUT="$ROOT/results/phase813_rlbench_close_microwave_top5_dev"

cd "$ROOT"
exec "$PYTHON" -u scripts/run_phase813_rlbench_close_microwave_top5_dev.py \
  --adapter "$ADAPTER" \
  --out "$OUT" \
  --parallel 4 \
  --port-base 53800 \
  --display-base 14800

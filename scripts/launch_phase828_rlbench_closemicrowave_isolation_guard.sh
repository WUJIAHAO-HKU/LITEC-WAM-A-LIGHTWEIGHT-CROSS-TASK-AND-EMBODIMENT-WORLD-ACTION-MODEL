#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
ADAPTER="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
OUT="$ROOT/results/phase828_rlbench_closemicrowave_isolation_guard"

cd "$ROOT"
exec "$PYTHON" -u scripts/run_phase828_rlbench_closemicrowave_isolation_guard.py \
  --adapter "$ADAPTER" \
  --out "$OUT" \
  --parallel 2 \
  --port-base 55000 \
  --display-base 16000

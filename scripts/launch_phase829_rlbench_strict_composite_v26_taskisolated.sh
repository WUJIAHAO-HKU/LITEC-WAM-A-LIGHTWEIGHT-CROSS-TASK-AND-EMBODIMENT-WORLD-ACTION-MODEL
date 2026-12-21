#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
ADAPTER="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
OUT="$ROOT/results/phase829_rlbench_strict_composite_v26_taskisolated"

cd "$ROOT"
exec "$PYTHON" -u scripts/run_phase829_rlbench_strict_composite_v26_taskisolated.py \
  --adapter "$ADAPTER" \
  --out "$OUT" \
  --parallel 2 \
  --port-base 55100 \
  --display-base 16100

#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PHASE514="$ROOT/results/phase514_rlbench_trainonly_adaptive_multiroute_gate"
OUT="$ROOT/results/phase515_rlbench_trainonly_progress_stall_multiroute_gate"
ADAPTER="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

while [[ ! -s "$PHASE514/summary.json" ]]; do
  sleep 30
done

mkdir -p "$OUT"
exec /root/miniconda3/envs/libero/bin/python -u \
  "$ROOT/scripts/run_phase515_rlbench_trainonly_progress_stall_multiroute_gate.py" \
  --adapter "$ADAPTER" \
  --out "$OUT" \
  --parallel 8 \
  --port-base 30000 \
  --display-base 5500

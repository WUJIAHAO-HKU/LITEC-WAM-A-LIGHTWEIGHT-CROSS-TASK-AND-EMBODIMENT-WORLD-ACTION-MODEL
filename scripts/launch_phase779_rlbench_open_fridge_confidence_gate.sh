#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
OUT=results/phase779_rlbench_open_fridge_confidence_gate
mkdir -p "$OUT"
"$PY" -u scripts/run_phase779_rlbench_open_fridge_confidence_gate.py \
  --adapter "$ADAPTER" --out "$OUT" --parallel 8 \
  --port-base 49100 --display-base 10300 > "$OUT/console.log" 2>&1
"$PY" scripts/select_phase779_rlbench_open_fridge_confidence_gate.py \
  > "$OUT/decision.console.log" 2>&1

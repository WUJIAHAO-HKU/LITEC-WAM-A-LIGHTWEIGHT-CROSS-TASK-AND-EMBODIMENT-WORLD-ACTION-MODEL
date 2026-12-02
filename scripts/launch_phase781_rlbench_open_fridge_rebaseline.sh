#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
OUT=results/phase781_rlbench_open_fridge_rebaseline
mkdir -p "$OUT"
"$PY" -u scripts/run_phase781_rlbench_open_fridge_rebaseline.py \
  --adapter "$ADAPTER" --out "$OUT" --parallel 4 \
  --port-base 49200 --display-base 10500 > "$OUT/console.log" 2>&1

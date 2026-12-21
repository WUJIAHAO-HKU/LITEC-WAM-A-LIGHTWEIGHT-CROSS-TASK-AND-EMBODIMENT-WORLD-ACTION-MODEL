#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase818_rlbench_strict_composite_v23_low_contention"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

mkdir -p "$OUT"
exec 9>"$OUT/launch.lock"
if ! flock -n 9; then
  exit 0
fi

cd "$PAPER"
/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase818_rlbench_strict_composite_v23_low_contention.py \
  --adapter "$ADAPTER" --out "$OUT" --parallel 2 \
  --port-base 54300 --display-base 15300

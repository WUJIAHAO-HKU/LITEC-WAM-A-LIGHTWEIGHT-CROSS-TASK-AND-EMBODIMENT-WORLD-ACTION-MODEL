#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase825_rlbench_strict_composite_v24_selected"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

mkdir -p "$OUT"
exec 9>"$OUT/launch.lock"
if ! flock -n 9; then
  exit 0
fi

cd "$PAPER"
/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase825_rlbench_strict_composite_v24_selected.py \
  --adapter "$ADAPTER" --out "$OUT" --parallel 2 \
  --port-base 54800 --display-base 15800

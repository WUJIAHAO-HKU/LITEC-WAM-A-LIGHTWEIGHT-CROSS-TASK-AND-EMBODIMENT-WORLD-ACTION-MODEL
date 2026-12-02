#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
BASELINE="$PAPER/results/phase819_rlbench_plug_selection_baseline"
CANDIDATE="$PAPER/results/phase820_rlbench_plug_selection_trainonly_margin2mm"

mkdir -p "$BASELINE" "$CANDIDATE"
exec 9>"$CANDIDATE/pair.lock"
if ! flock -n 9; then
  exit 0
fi

cd "$PAPER"
if [[ ! -f "$BASELINE/summary.json" ]]; then
  /root/miniconda3/envs/libero/bin/python -u \
    scripts/run_phase819_rlbench_plug_selection_baseline.py \
    --adapter "$ADAPTER" --out "$BASELINE" --parallel 1 \
    --port-base 54400 --display-base 15400
fi

if [[ ! -f "$CANDIDATE/summary.json" ]]; then
  /root/miniconda3/envs/libero/bin/python -u \
    scripts/run_phase820_rlbench_plug_selection_trainonly_margin2mm.py \
    --adapter "$ADAPTER" --out "$CANDIDATE" --parallel 1 \
    --port-base 54500 --display-base 15500
fi

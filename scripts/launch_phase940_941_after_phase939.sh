#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
SELECTION="$PAPER/results/phase939_rlbench_open_fridge_progress_splice_selection/paired_summary.json"
GATE="$PAPER/results/phase940_rlbench_open_fridge_progress_splice_gate"
FULL="$PAPER/results/phase941_rlbench_strict_composite_v29_progress_splice"

mkdir -p "$GATE"
exec 9>"$GATE/watcher.lock"
if ! flock -n 9; then
  exit 0
fi
cd "$PAPER"

while [[ ! -f "$SELECTION" ]]; do
  sleep 20
done
if [[ "$("$PY" -c "import json; print(int(json.load(open('$SELECTION'))['accepted_for_development_gate']))")" != 1 ]]; then
  date -Iseconds >"$GATE/not_launched_selection_rejected.txt"
  exit 0
fi

if [[ ! -f "$GATE/summary.json" ]]; then
  "$PY" -u scripts/run_phase940_rlbench_open_fridge_progress_splice_gate.py \
    --adapter "$ADAPTER" \
    --out "$GATE" \
    --parallel 1 \
    --port-base 44500 \
    --display-base 28500 \
    >"$GATE/launcher.log" 2>&1
fi
"$PY" scripts/compare_phase940_open_fridge_progress_splice_gate.py \
  >"$GATE/paired_compare.log" 2>&1
if [[ "$("$PY" -c "import json; print(int(json.load(open('$GATE/paired_summary.json'))['accepted_for_full_mt15_regression']))")" != 1 ]]; then
  date -Iseconds >"$GATE/full_mt15_not_launched_gate_rejected.txt"
  exit 0
fi

mkdir -p "$FULL"
if [[ ! -f "$FULL/summary.json" ]]; then
  "$PY" -u scripts/run_phase941_rlbench_strict_composite_v29_progress_splice.py \
    --adapter "$ADAPTER" \
    --out "$FULL" \
    --parallel 2 \
    --port-base 44600 \
    --display-base 28600 \
    >"$FULL/launcher.log" 2>&1
fi

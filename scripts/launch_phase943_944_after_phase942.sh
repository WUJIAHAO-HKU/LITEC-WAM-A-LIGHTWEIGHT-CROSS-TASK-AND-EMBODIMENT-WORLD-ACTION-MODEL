#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
SELECTION="$PAPER/results/phase942_rlbench_open_fridge_contact_aware_splice_selection/paired_summary.json"
GATE="$PAPER/results/phase943_rlbench_open_fridge_contact_aware_splice_gate"
FULL="$PAPER/results/phase944_rlbench_strict_composite_v29_contact_aware_splice"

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
  "$PY" -u scripts/run_phase943_rlbench_open_fridge_contact_aware_splice_gate.py \
    --adapter "$ADAPTER" \
    --out "$GATE" \
    --parallel 1 \
    --port-base 44800 \
    --display-base 28800 \
    >"$GATE/launcher.log" 2>&1
fi
"$PY" scripts/compare_phase943_open_fridge_contact_aware_splice_gate.py \
  >"$GATE/paired_compare.log" 2>&1
if [[ "$("$PY" -c "import json; print(int(json.load(open('$GATE/paired_summary.json'))['accepted_for_full_mt15_regression']))")" != 1 ]]; then
  date -Iseconds >"$GATE/full_mt15_not_launched_gate_rejected.txt"
  exit 0
fi

mkdir -p "$FULL"
if [[ ! -f "$FULL/summary.json" ]]; then
  "$PY" -u scripts/run_phase944_rlbench_strict_composite_v29_contact_aware_splice.py \
    --adapter "$ADAPTER" \
    --out "$FULL" \
    --parallel 2 \
    --port-base 44900 \
    --display-base 28900 \
    >"$FULL/launcher.log" 2>&1
fi

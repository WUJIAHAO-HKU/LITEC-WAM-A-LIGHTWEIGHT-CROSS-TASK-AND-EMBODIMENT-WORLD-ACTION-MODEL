#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
DECISION="$PAPER/results/phase939_rlbench_open_fridge_progress_splice_selection/paired_summary.json"
ROOT="$PAPER/results/phase942_rlbench_open_fridge_contact_aware_splice_selection"

mkdir -p "$ROOT"
exec 9>"$ROOT/watcher.lock"
if ! flock -n 9; then
  exit 0
fi
cd "$PAPER"

while [[ ! -f "$DECISION" ]]; do
  sleep 20
done
if [[ "$("$PY" -c "import json; print(int(json.load(open('$DECISION'))['accepted_for_development_gate']))")" == 1 ]]; then
  date -Iseconds >"$ROOT/not_launched_phase939_accepted.txt"
  exit 0
fi

if [[ ! -f "$ROOT/summary.json" ]]; then
  "$PY" -u scripts/run_phase942_rlbench_open_fridge_contact_aware_splice_selection.py \
    --adapter "$ADAPTER" \
    --out "$ROOT" \
    --parallel 1 \
    --port-base 44700 \
    --display-base 28700 \
    >"$ROOT/launcher.log" 2>&1
fi
"$PY" scripts/compare_phase942_open_fridge_contact_aware_splice.py \
  >"$ROOT/paired_compare.log" 2>&1

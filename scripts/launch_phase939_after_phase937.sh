#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
WAIT_ROOT="$PAPER/results/phase937_rlbench_open_fridge_route_outcome_gate"
ROOT="$PAPER/results/phase939_rlbench_open_fridge_progress_splice_selection"

mkdir -p "$ROOT"
exec 9>"$ROOT/watcher.lock"
if ! flock -n 9; then
  exit 0
fi
cd "$PAPER"

while [[ ! -f "$WAIT_ROOT/summary.json" ]]; do
  sleep 20
done

run_variant() {
  local variant="$1"
  local port_base="$2"
  local display_base="$3"
  local out="$ROOT/$variant"
  if [[ -f "$out/summary.json" ]]; then
    return 0
  fi
  EIWAM_PHASE939_VARIANT="$variant" \
    "$PY" -u scripts/run_phase939_rlbench_open_fridge_progress_splice_selection.py \
      --adapter "$ADAPTER" \
      --out "$out" \
      --parallel 1 \
      --port-base "$port_base" \
      --display-base "$display_base" \
      >"$ROOT/$variant.launcher.log" 2>&1
}

run_variant baseline 44300 28300
run_variant progress_splice 44400 28400
"$PY" scripts/compare_phase939_open_fridge_progress_splice.py \
  >"$ROOT/paired_compare.log" 2>&1

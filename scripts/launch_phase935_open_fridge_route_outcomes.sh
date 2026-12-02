#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
ROOT="$PAPER/results/phase935_rlbench_open_fridge_route_outcomes"

mkdir -p "$ROOT"
exec 9>"$ROOT/runner.lock"
if ! flock -n 9; then
  exit 0
fi
cd "$PAPER"

run_rank() {
  local rank="$1"
  local port_base="$2"
  local display_base="$3"
  local out="$ROOT/rank${rank}"
  if [[ -f "$out/summary.json" ]]; then
    return 0
  fi
  EIWAM_FORCED_ROUTE_RANK="$rank" \
    "$PY" -u scripts/run_phase935_rlbench_open_fridge_selection_forced_rank.py \
      --adapter "$ADAPTER" \
      --out "$out" \
      --parallel 1 \
      --port-base "$port_base" \
      --display-base "$display_base" \
      >"$ROOT/rank${rank}.launcher.log" 2>&1
}

# Two independent ranks at once keeps GPU use modest and avoids the severe
# planner/physics nondeterminism observed at four-way concurrency.
for pair in "0 1" "2 3" "4 5"; do
  read -r left right <<<"$pair"
  run_rank "$left" "$((43800 + left * 20))" "$((27800 + left * 20))" &
  left_pid=$!
  run_rank "$right" "$((43800 + right * 20))" "$((27800 + right * 20))" &
  right_pid=$!
  wait "$left_pid"
  wait "$right_pid"
done

date -Iseconds >"$ROOT/collection_complete.txt"

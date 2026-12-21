#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
TOP5_DECISION="$PAPER/results/phase856_rlbench_open_fridge_top5_pair/decision.json"
BASELINE="$PAPER/results/phase856_rlbench_open_fridge_top5_pair/baseline"
OUT="$PAPER/results/phase861_rlbench_open_fridge_selection_relative_rebase"
DECISION="$PAPER/results/phase862_rlbench_open_fridge_relative_rebase_decision/decision.json"
CHAIN="$PAPER/results/phase862_open_fridge_relative_rebase_chain"

mkdir -p "$CHAIN"
exec 9>"$CHAIN/runner.lock"
if ! flock -n 9; then
  exit 0
fi
cd "$PAPER"

while [[ ! -f "$TOP5_DECISION" ]]; do sleep 20; done
if $PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["accepted"] else 1)' "$TOP5_DECISION"; then
  printf '%s\n' "top5_accepted=1" > "$CHAIN/status.txt"
  exit 0
fi

$PY -u scripts/run_phase861_rlbench_open_fridge_selection_relative_rebase.py \
  --adapter "$ADAPTER" \
  --out "$OUT" \
  --parallel 2 \
  --port-base 65350 \
  --display-base 26350

set +e
$PY scripts/select_phase862_rlbench_open_fridge_relative_rebase.py \
  --baseline "$BASELINE" \
  --candidate "$OUT" \
  --out "$DECISION"
status=$?
set -e
printf '%s\n' "selection_exit=$status" > "$CHAIN/status.txt"
exit 0

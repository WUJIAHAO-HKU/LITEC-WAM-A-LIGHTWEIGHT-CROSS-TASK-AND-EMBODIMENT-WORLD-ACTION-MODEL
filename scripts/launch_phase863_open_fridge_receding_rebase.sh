#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
PHASE862="$PAPER/results/phase862_rlbench_open_fridge_relative_rebase_decision/decision.json"
BASELINE="$PAPER/results/phase856_rlbench_open_fridge_top5_pair/baseline"
OUT="$PAPER/results/phase863_rlbench_open_fridge_selection_receding_rebase"
DECISION="$PAPER/results/phase864_rlbench_open_fridge_receding_rebase_decision/decision.json"
CHAIN="$PAPER/results/phase864_open_fridge_receding_rebase_chain"

mkdir -p "$CHAIN"
exec 9>"$CHAIN/runner.lock"
if ! flock -n 9; then
  exit 0
fi
cd "$PAPER"

while [[ ! -f "$PHASE862" ]]; do sleep 20; done
if $PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["accepted"] else 1)' "$PHASE862"; then
  printf '%s\n' "single_rebase_accepted=1" > "$CHAIN/status.txt"
  exit 0
fi

$PY -u scripts/run_phase863_rlbench_open_fridge_selection_receding_rebase.py \
  --adapter "$ADAPTER" \
  --out "$OUT" \
  --parallel 2 \
  --port-base 65250 \
  --display-base 26250

set +e
$PY scripts/select_phase862_rlbench_open_fridge_relative_rebase.py \
  --baseline "$BASELINE" \
  --candidate "$OUT" \
  --out "$DECISION" \
  --schema sparseroute-wam.rlbench-phase864-open-fridge-receding-rebase-decision.v1
status=$?
set -e
printf '%s\n' "selection_exit=$status" > "$CHAIN/status.txt"
exit 0

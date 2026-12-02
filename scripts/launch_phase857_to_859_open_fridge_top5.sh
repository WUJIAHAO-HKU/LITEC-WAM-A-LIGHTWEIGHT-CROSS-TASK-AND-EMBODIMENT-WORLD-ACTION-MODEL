#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
SELECTION="$PAPER/results/phase856_rlbench_open_fridge_top5_pair/decision.json"
DEV="$PAPER/results/phase857_rlbench_open_fridge_dev_top5"
DEV_DECISION="$PAPER/results/phase858_rlbench_open_fridge_top5_dev_decision/decision.json"
FULL="$PAPER/results/phase859_rlbench_strict_composite_v24_openfridge_top5"
CHAIN="$PAPER/results/phase859_open_fridge_top5_chain"

mkdir -p "$CHAIN"
exec 9>"$CHAIN/runner.lock"
if ! flock -n 9; then
  exit 0
fi
cd "$PAPER"

while [[ ! -f "$SELECTION" ]]; do sleep 20; done
if ! $PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["accepted"] else 1)' "$SELECTION"; then
  printf '%s\n' "selection_rejected=1" > "$CHAIN/status.txt"
  exit 0
fi

$PY -u scripts/run_phase857_rlbench_open_fridge_dev_top5.py \
  --adapter "$ADAPTER" \
  --out "$DEV" \
  --parallel 2 \
  --port-base 65700 \
  --display-base 26700

set +e
$PY scripts/select_phase858_rlbench_open_fridge_top5_dev.py \
  --baseline results/phase815_rlbench_strict_composite_v23_closemicrowave_top5 \
  --candidate "$DEV" \
  --selection-decision "$SELECTION" \
  --out "$DEV_DECISION"
dev_status=$?
set -e
if [[ "$dev_status" -ne 0 ]]; then
  printf '%s\n' "development_rejected=1" > "$CHAIN/status.txt"
  exit 0
fi

$PY -u scripts/run_phase859_rlbench_strict_composite_v24_openfridge_top5.py \
  --adapter "$ADAPTER" \
  --out "$FULL" \
  --parallel 4 \
  --port-base 65900 \
  --display-base 26900

set +e
$PY scripts/select_phase815_rlbench_close_microwave_top5.py \
  --candidate "$FULL" \
  --out results/phase860_rlbench_strict_composite_v24_decision/decision.json
full_status=$?
set -e
printf '%s\n' \
  "development_exit=$dev_status" \
  "full_gate_exit=$full_status" > "$CHAIN/status.txt"
exit 0

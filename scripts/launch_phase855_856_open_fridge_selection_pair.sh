#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
ROOT="$PAPER/results/phase856_rlbench_open_fridge_top5_pair"

mkdir -p "$ROOT"
exec 9>"$ROOT/runner.lock"
if ! flock -n 9; then
  exit 0
fi
cd "$PAPER"

# Finish the already-running Plug selection first so both paired OpenFridge
# variants see the same deliberately low simulator contention.
while pgrep -f '[r]un_phase853_rlbench_plug_selection_se3_push.py' >/dev/null; do
  sleep 20
done

if [[ ! -f "$ROOT/baseline/summary.json" ]]; then
  $PY -u scripts/run_phase855_rlbench_open_fridge_selection_baseline.py \
    --adapter "$ADAPTER" \
    --out "$ROOT/baseline" \
    --parallel 2 \
    --port-base 65500 \
    --display-base 26500
fi

$PY -u scripts/run_phase856_rlbench_open_fridge_selection_top5.py \
  --adapter "$ADAPTER" \
  --out "$ROOT/candidate" \
  --parallel 2 \
  --port-base 65400 \
  --display-base 26400

set +e
$PY scripts/select_phase856_rlbench_open_fridge_top5.py \
  --baseline "$ROOT/baseline" \
  --candidate "$ROOT/candidate" \
  --out "$ROOT/decision.json"
status=$?
set -e
printf '%s\n' "selection_exit=$status" > "$ROOT/status.txt"
exit 0

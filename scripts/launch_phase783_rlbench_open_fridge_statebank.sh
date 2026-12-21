#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
OUT=results/phase783_rlbench_open_fridge_statebank
while [[ ! -f results/phase784_rlbench_open_fridge_state_bank/summary.json ]]; do sleep 5; done
"$PY" -c "import json; assert json.load(open('results/phase784_rlbench_open_fridge_state_bank/summary.json'))['verified']"
mkdir -p "$OUT/baseline" "$OUT/raw" "$OUT/gated"

"$PY" -u scripts/run_phase783_rlbench_open_fridge_statebank_baseline.py \
  --adapter "$ADAPTER" --out "$OUT/baseline" --parallel 4 \
  --port-base 49300 --display-base 10700 > "$OUT/baseline/console.log" 2>&1 & a=$!
PHASE775_VARIANT=broad "$PY" -u scripts/run_phase783_rlbench_open_fridge_statebank_raw.py \
  --adapter "$ADAPTER" --out "$OUT/raw" --parallel 4 \
  --port-base 49400 --display-base 10800 > "$OUT/raw/console.log" 2>&1 & b=$!
"$PY" -u scripts/run_phase783_rlbench_open_fridge_statebank_gated.py \
  --adapter "$ADAPTER" --out "$OUT/gated" --parallel 4 \
  --port-base 49500 --display-base 10900 > "$OUT/gated/console.log" 2>&1 & c=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
wait "$c" || status=1
if [[ "$status" -eq 0 ]]; then
  "$PY" scripts/select_phase783_rlbench_open_fridge_statebank.py \
    > "$OUT/decision.console.log" 2>&1
fi
exit "$status"

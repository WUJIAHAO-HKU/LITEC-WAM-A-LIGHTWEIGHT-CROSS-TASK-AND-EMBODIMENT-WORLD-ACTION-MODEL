#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
OUT=results/phase769_rlbench_open_fridge_event_release_calibration
mkdir -p "$OUT"

run_one() {
  local after="$1" port="$2" display="$3"
  mkdir -p "$OUT/after$after"
  PHASE769_AFTER="$after" "$PY" -u scripts/run_phase769_rlbench_open_fridge_event_release_calibration.py \
    --adapter "$ADAPTER" --out "$OUT/after$after" --parallel 4 \
    --port-base "$port" --display-base "$display" > "$OUT/after$after/console.log" 2>&1
}

run_one 4 48400 9600 & a=$!
run_one 8 48500 9700 & b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
if [[ "$status" -eq 0 ]]; then
  "$PY" scripts/select_phase769_rlbench_open_fridge_event_release.py \
    > "$OUT/decision.console.log" 2>&1
fi
exit "$status"

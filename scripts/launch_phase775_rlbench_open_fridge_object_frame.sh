#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
OUT=results/phase775_rlbench_open_fridge_object_frame_calibration
mkdir -p "$OUT"

run_one() {
  local variant="$1" port="$2" display="$3"
  mkdir -p "$OUT/$variant"
  PHASE775_VARIANT="$variant" "$PY" -u scripts/run_phase775_rlbench_open_fridge_object_frame_calibration.py \
    --adapter "$ADAPTER" --out "$OUT/$variant" --parallel 4 \
    --port-base "$port" --display-base "$display" > "$OUT/$variant/console.log" 2>&1
}

run_one mean 48800 10000 & a=$!
run_one broad 48900 10100 & b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
if [[ "$status" -eq 0 ]]; then
  "$PY" scripts/select_phase775_rlbench_open_fridge_object_frame.py \
    > "$OUT/decision.console.log" 2>&1
fi
exit "$status"

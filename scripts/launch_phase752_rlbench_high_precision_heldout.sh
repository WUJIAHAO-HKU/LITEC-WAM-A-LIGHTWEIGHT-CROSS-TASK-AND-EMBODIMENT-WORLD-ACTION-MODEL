#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
CAL=results/phase751_rlbench_high_precision_point_residual_calibration
OUT=results/phase752_rlbench_high_precision_point_residual_heldout
mkdir -p "$OUT"

while [[ ! -s "$CAL/comparison.json" ]]; do sleep 15; done
"$PY" scripts/select_phase751_rlbench_high_precision_calibration.py \
  > "$CAL/decision.console.log" 2>&1

accepted() {
  "$PY" - "$1" <<'PY'
import json,sys
d=json.load(open('results/phase751_rlbench_high_precision_point_residual_calibration/decision.json'))
raise SystemExit(0 if d['decisions'][sys.argv[1]]['accepted'] else 1)
PY
}

pids=()
if accepted plug; then
  mkdir -p "$OUT/plug"
  PHASE752_TASK=plug "$PY" -u scripts/run_phase752_rlbench_high_precision_point_residual_heldout.py \
    --adapter "$ADAPTER" --out "$OUT/plug" --parallel 4 \
    --port-base 37000 --display-base 7500 > "$OUT/plug/console.log" 2>&1 &
  pids+=("$!")
fi
if accepted put; then
  mkdir -p "$OUT/put"
  PHASE752_TASK=put "$PY" -u scripts/run_phase752_rlbench_high_precision_point_residual_heldout.py \
    --adapter "$ADAPTER" --out "$OUT/put" --parallel 4 \
    --port-base 37100 --display-base 7600 > "$OUT/put/console.log" 2>&1 &
  pids+=("$!")
fi
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
exit "$status"

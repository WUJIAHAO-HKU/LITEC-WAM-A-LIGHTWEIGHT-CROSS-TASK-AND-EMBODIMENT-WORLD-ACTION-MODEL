#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
DEC=results/phase757_rlbench_stagnation_point_recovery_calibration/decision.json
OUT=results/phase758_rlbench_stagnation_point_recovery_heldout
mkdir -p "$OUT"
while [[ ! -s "$DEC" ]]; do sleep 15; done
accepted() {
  "$PY" - "$1" <<'PY'
import json,sys
d=json.load(open('results/phase757_rlbench_stagnation_point_recovery_calibration/decision.json'))
raise SystemExit(0 if d['decisions'][sys.argv[1]]['accepted'] else 1)
PY
}
pids=()
if accepted plug; then
  mkdir -p "$OUT/plug"
  PHASE758_TASK=plug "$PY" -u scripts/run_phase758_rlbench_stagnation_recovery_heldout.py \
    --adapter "$ADAPTER" --out "$OUT/plug" --parallel 4 \
    --port-base 43000 --display-base 8300 > "$OUT/plug/console.log" 2>&1 & pids+=("$!")
fi
if accepted put; then
  mkdir -p "$OUT/put"
  PHASE758_TASK=put "$PY" -u scripts/run_phase758_rlbench_stagnation_recovery_heldout.py \
    --adapter "$ADAPTER" --out "$OUT/put" --parallel 4 \
    --port-base 43100 --display-base 8400 > "$OUT/put/console.log" 2>&1 & pids+=("$!")
fi
status=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then status=1; fi; done
exit "$status"

#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
PREV=results/phase759_rlbench_stagnation_recovery_selection/decision.json
FULL=results/phase760_rlbench_strict_composite_v24/summary.json
OUT=results/phase761_rlbench_open_fridge_deanchor_calibration
mkdir -p "$OUT"
while [[ ! -s "$PREV" ]]; do sleep 15; done
if "$PY" - <<'PY'
import json
d=json.load(open('results/phase759_rlbench_stagnation_recovery_selection/decision.json'))
raise SystemExit(0 if any(x['accepted'] for x in d['decisions'].values()) else 1)
PY
then while [[ ! -s "$FULL" ]]; do sleep 15; done; fi

PHASE761_VARIANT=exact "$PY" -u scripts/run_phase761_rlbench_open_fridge_deanchor_calibration.py \
  --adapter "$ADAPTER" --out "$OUT/exact" --parallel 4 \
  --port-base 45000 --display-base 8700 > "$OUT/exact.console.log" 2>&1 & p1=$!
PHASE761_VARIANT=fast "$PY" -u scripts/run_phase761_rlbench_open_fridge_deanchor_calibration.py \
  --adapter "$ADAPTER" --out "$OUT/fast" --parallel 4 \
  --port-base 45100 --display-base 8800 > "$OUT/fast.console.log" 2>&1 & p2=$!
status=0
if ! wait "$p1"; then status=1; fi
if ! wait "$p2"; then status=1; fi
if [[ "$status" -eq 0 ]]; then
  "$PY" scripts/select_phase761_rlbench_open_fridge_deanchor.py > "$OUT/decision.console.log" 2>&1
fi
exit "$status"

#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
CAL=results/phase769_rlbench_open_fridge_event_release_calibration/decision.json
OUT=results/phase770_rlbench_open_fridge_event_release_heldout
mkdir -p "$OUT"
while [[ ! -s "$CAL" ]]; do sleep 15; done
if "$PY" - <<'PY'
import json
d=json.load(open('results/phase769_rlbench_open_fridge_event_release_calibration/decision.json'))
raise SystemExit(0 if d['accepted'] else 1)
PY
then
  "$PY" -u scripts/run_phase770_rlbench_open_fridge_event_release_heldout.py \
    --adapter "$ADAPTER" --out "$OUT" --parallel 4 \
    --port-base 48600 --display-base 9800 > "$OUT/console.log" 2>&1
  "$PY" scripts/select_phase771_rlbench_open_fridge_event_release_heldout.py \
    > results/phase771_selector.console.log 2>&1
fi

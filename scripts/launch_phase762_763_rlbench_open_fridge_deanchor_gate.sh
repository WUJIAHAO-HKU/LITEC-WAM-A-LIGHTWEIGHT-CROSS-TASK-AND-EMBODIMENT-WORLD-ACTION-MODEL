#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
CAL=results/phase761_rlbench_open_fridge_deanchor_calibration/decision.json
HOLD=results/phase762_rlbench_open_fridge_deanchor_heldout
SEL=results/phase763_rlbench_open_fridge_deanchor_selection
mkdir -p "$HOLD" "$SEL"
while [[ ! -s "$CAL" ]]; do sleep 15; done
if "$PY" - <<'PY'
import json
d=json.load(open('results/phase761_rlbench_open_fridge_deanchor_calibration/decision.json'))
raise SystemExit(0 if d['accepted'] else 1)
PY
then
  "$PY" -u scripts/run_phase762_rlbench_open_fridge_deanchor_heldout.py \
    --adapter "$ADAPTER" --out "$HOLD" --parallel 4 \
    --port-base 46000 --display-base 8900 > "$HOLD/console.log" 2>&1
  "$PY" scripts/select_phase763_rlbench_open_fridge_deanchor_heldout.py \
    > "$SEL/decision.console.log" 2>&1
fi

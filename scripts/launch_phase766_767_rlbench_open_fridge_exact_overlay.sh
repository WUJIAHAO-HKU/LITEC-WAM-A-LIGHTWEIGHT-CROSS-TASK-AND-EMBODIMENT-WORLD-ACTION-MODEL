#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
CAL=results/phase765_rlbench_open_fridge_exact_reproduction/decision.json
OUT=results/phase766_rlbench_open_fridge_exact_overlay_heldout
mkdir -p "$OUT"
while [[ ! -s "$CAL" ]]; do sleep 15; done
if "$PY" - <<'PY'
import json
d=json.load(open('results/phase765_rlbench_open_fridge_exact_reproduction/decision.json'))
raise SystemExit(0 if d['accepted'] else 1)
PY
then
  PHASE765_VARIANT=overlay "$PY" -u scripts/run_phase766_rlbench_open_fridge_exact_overlay_heldout.py \
    --adapter "$ADAPTER" --out "$OUT" --parallel 4 \
    --port-base 48200 --display-base 9400 > "$OUT/console.log" 2>&1
  "$PY" scripts/select_phase767_rlbench_open_fridge_exact_overlay_heldout.py \
    > results/phase767_selector.console.log 2>&1
fi

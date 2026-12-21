#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
DEC=results/phase767_rlbench_open_fridge_exact_overlay_selection/decision.json
OUT=results/phase768_rlbench_strict_composite_v25
mkdir -p "$OUT"
while [[ ! -s "$DEC" ]]; do sleep 15; done
if "$PY" - <<'PY'
import json
d=json.load(open('results/phase767_rlbench_open_fridge_exact_overlay_selection/decision.json'))
raise SystemExit(0 if d['accepted'] else 1)
PY
then
  "$PY" -u scripts/run_phase768_rlbench_strict_composite_v25.py \
    --adapter "$ADAPTER" --out "$OUT" --parallel 8 \
    --port-base 48300 --display-base 9500 > "$OUT/console.log" 2>&1
fi

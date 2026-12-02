#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
CAL=results/phase751_rlbench_high_precision_point_residual_calibration/decision.json
HOLD=results/phase752_rlbench_high_precision_point_residual_heldout
SEL=results/phase753_rlbench_high_precision_heldout_selection
FULL=results/phase754_rlbench_strict_composite_v23
mkdir -p "$SEL" "$FULL"

while [[ ! -s "$CAL" ]]; do sleep 15; done
for short in plug put; do
  if "$PY" - "$short" <<'PY'
import json,sys
d=json.load(open('results/phase751_rlbench_high_precision_point_residual_calibration/decision.json'))
raise SystemExit(0 if d['decisions'][sys.argv[1]]['accepted'] else 1)
PY
  then
    while [[ ! -s "$HOLD/$short/summary.json" ]]; do sleep 15; done
  fi
done

"$PY" scripts/select_phase753_rlbench_high_precision_heldout.py \
  > "$SEL/decision.console.log" 2>&1
if "$PY" - <<'PY'
import json
d=json.load(open('results/phase753_rlbench_high_precision_heldout_selection/decision.json'))
raise SystemExit(0 if any(x['accepted'] for x in d['decisions'].values()) else 1)
PY
then
  "$PY" -u scripts/run_phase754_rlbench_strict_composite_v23.py \
    --adapter "$ADAPTER" --out "$FULL" --parallel 8 \
    --port-base 38000 --display-base 7700 > "$FULL/console.log" 2>&1
fi

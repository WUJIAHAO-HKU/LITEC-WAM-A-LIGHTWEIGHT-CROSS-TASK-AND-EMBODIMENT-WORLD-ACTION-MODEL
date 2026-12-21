#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
CAL=results/phase757_rlbench_stagnation_point_recovery_calibration/decision.json
HOLD=results/phase758_rlbench_stagnation_point_recovery_heldout
SEL=results/phase759_rlbench_stagnation_recovery_selection
FULL=results/phase760_rlbench_strict_composite_v24
mkdir -p "$SEL" "$FULL"
while [[ ! -s "$CAL" ]]; do sleep 15; done
for short in plug put; do
  if "$PY" - "$short" <<'PY'
import json,sys
d=json.load(open('results/phase757_rlbench_stagnation_point_recovery_calibration/decision.json'))
raise SystemExit(0 if d['decisions'][sys.argv[1]]['accepted'] else 1)
PY
  then
    while [[ ! -s "$HOLD/$short/summary.json" ]]; do sleep 15; done
  fi
done
"$PY" scripts/select_phase759_rlbench_stagnation_recovery_heldout.py \
  > "$SEL/decision.console.log" 2>&1
if "$PY" - <<'PY'
import json
d=json.load(open('results/phase759_rlbench_stagnation_recovery_selection/decision.json'))
raise SystemExit(0 if any(x['accepted'] for x in d['decisions'].values()) else 1)
PY
then
  "$PY" -u scripts/run_phase760_rlbench_strict_composite_v24.py \
    --adapter "$ADAPTER" --out "$FULL" --parallel 8 \
    --port-base 44000 --display-base 8500 > "$FULL/console.log" 2>&1
fi

#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
ROOT=results/phase751_rlbench_high_precision_point_residual_calibration
mkdir -p "$ROOT"

# Phase749's launcher writes all four horizon-specific selections atomically.
while [[ ! -f results/phase749_rlbench_high_precision_point_route/selected_plug_h2/summary.json \
      || ! -f results/phase749_rlbench_high_precision_point_route/selected_plug_h4/summary.json \
      || ! -f results/phase749_rlbench_high_precision_point_route/selected_put_h2/summary.json \
      || ! -f results/phase749_rlbench_high_precision_point_route/selected_put_h4/summary.json ]]; do
  sleep 15
done

run_one() {
  local short="$1" horizon="$2" port="$3" display="$4"
  local out="$ROOT/${short}_h${horizon}_w025"
  mkdir -p "$out"
  PHASE751_TASK="$short" PHASE751_HORIZON="$horizon" PHASE751_WEIGHT=0.25 \
    "$PY" -u scripts/run_phase751_rlbench_high_precision_point_residual_calibration.py \
      --adapter "$ADAPTER" --out "$out" --parallel 2 \
      --port-base "$port" --display-base "$display" \
      > "$out/console.log" 2>&1
}

run_one plug 2 36000 7100 & p1=$!
run_one plug 4 36100 7200 & p2=$!
run_one put  2 36200 7300 & p3=$!
run_one put  4 36300 7400 & p4=$!
wait "$p1" "$p2" "$p3" "$p4"
"$PY" - <<'PY'
import json
from pathlib import Path

root = Path('results/phase751_rlbench_high_precision_point_residual_calibration')
rows = []
for path in sorted(root.glob('*_w025/summary.json')):
    summary = json.loads(path.read_text())
    rows.append({
        'variant': path.parent.name,
        'successes': summary['successes'],
        'trials': summary['trials'],
        'errors': summary['errors'],
    })
(root / 'comparison.json').write_text(json.dumps({
    'schema': 'sparseroute-wam.rlbench-phase751-comparison.v1',
    'calibration_episode_indices': [72, 75],
    'official_validation_used': False,
    'sealed_test_used': False,
    'candidates': rows,
}, indent=2) + '\n')
PY

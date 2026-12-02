#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
P974="$ROOT/results/phase974_rlbench_open_fridge_forward_ridge_selection"
P975="$ROOT/results/phase975_rlbench_open_fridge_forward_ridge_gate"
P976="$ROOT/results/phase976_rlbench_strict_composite_v30_forward_ridge"
cd "$ROOT"

while [[ ! -f "$P974/paired_summary.json" ]]; do sleep 2; done
if ! /root/miniconda3/envs/libero/bin/python - <<'PY'
import json
from pathlib import Path
p = Path('/root/blockdata/SparseRoute-WAM-Paper/results/phase974_rlbench_open_fridge_forward_ridge_selection/paired_summary.json')
raise SystemExit(0 if json.loads(p.read_text())['accepted_for_development_gate'] else 1)
PY
then
  exit 0
fi

/root/miniconda3/envs/libero/bin/python -u scripts/run_phase975_rlbench_open_fridge_forward_ridge_gate.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$P975" --parallel 2 --port-base 45350 --display-base 29350 \
  > results/phase975_supervisor.log 2>&1
/root/miniconda3/envs/libero/bin/python scripts/compare_phase975_open_fridge_forward_ridge_gate.py \
  > "$P975/paired_summary.console.log" 2>&1
if ! /root/miniconda3/envs/libero/bin/python - <<'PY'
import json
from pathlib import Path
p = Path('/root/blockdata/SparseRoute-WAM-Paper/results/phase975_rlbench_open_fridge_forward_ridge_gate/paired_summary.json')
raise SystemExit(0 if json.loads(p.read_text())['accepted_for_full_regression'] else 1)
PY
then
  exit 0
fi

/root/miniconda3/envs/libero/bin/python -u scripts/run_phase976_rlbench_strict_composite_v30_forward_ridge.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$P976" --parallel 2 --port-base 45370 --display-base 29370 \
  > results/phase976_supervisor.log 2>&1
/root/miniconda3/envs/libero/bin/python scripts/compare_phase976_strict_composite_v30.py \
  > "$P976/paired_champion_audit.console.log" 2>&1

#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
P975="$ROOT/results/phase975_rlbench_open_fridge_forward_ridge_gate"
P977="$ROOT/results/phase977_rlbench_strict_composite_v31_endpoint_forward_ridge"
cd "$ROOT"
while [[ ! -f "$P975/paired_summary.json" ]]; do sleep 2; done
if ! /root/miniconda3/envs/libero/bin/python - <<'PY'
import json
from pathlib import Path
p = Path('/root/blockdata/SparseRoute-WAM-Paper/results/phase975_rlbench_open_fridge_forward_ridge_gate/paired_summary.json')
raise SystemExit(0 if json.loads(p.read_text())['accepted_for_full_regression'] else 1)
PY
then
  exit 0
fi
/root/miniconda3/envs/libero/bin/python -u scripts/run_phase977_rlbench_strict_composite_v31_endpoint_forward_ridge.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$P977" --parallel 2 --port-base 45400 --display-base 29400 \
  > results/phase977_supervisor.log 2>&1
/root/miniconda3/envs/libero/bin/python scripts/compare_phase977_strict_composite_v31.py \
  > "$P977/paired_champion_audit.console.log" 2>&1

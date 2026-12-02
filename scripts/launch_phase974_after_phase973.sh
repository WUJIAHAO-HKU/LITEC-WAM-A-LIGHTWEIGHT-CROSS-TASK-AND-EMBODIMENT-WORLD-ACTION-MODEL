#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
P973="$ROOT/results/phase973_rlbench_open_fridge_forward_ridge_core2"
P974="$ROOT/results/phase974_rlbench_open_fridge_forward_ridge_selection"
cd "$ROOT"
while [[ ! -f "$P973/summary.json" ]]; do sleep 2; done

if ! /root/miniconda3/envs/libero/bin/python - <<'PY'
import json
from pathlib import Path
root = Path('/root/blockdata/SparseRoute-WAM-Paper/results')
candidate = root / 'phase973_rlbench_open_fridge_forward_ridge_core2'
baseline = root / 'phase939_rlbench_open_fridge_progress_splice_selection/baseline'
def read(where, seed):
    p = where / 'closed_loop_gate' / f'open_fridge_seed{seed}' / 'open_fridge.json'
    return json.loads(p.read_text())['rollouts'][0]
for seed in (730065, 730066):
    c, b = read(candidate, seed), read(baseline, seed)
    assert c['initial_observation_fingerprint'] == b['initial_observation_fingerprint']
    assert c.get('error') is None
assert read(candidate, 730065)['success']
assert read(candidate, 730066)['success']
PY
then
  exit 0
fi

/root/miniconda3/envs/libero/bin/python -u scripts/run_phase974_rlbench_open_fridge_forward_ridge_selection.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$P974" --parallel 2 --port-base 45330 --display-base 29330 \
  > results/phase974_supervisor.log 2>&1
/root/miniconda3/envs/libero/bin/python scripts/compare_phase974_open_fridge_forward_ridge_selection.py \
  > "$P974/paired_summary.console.log" 2>&1

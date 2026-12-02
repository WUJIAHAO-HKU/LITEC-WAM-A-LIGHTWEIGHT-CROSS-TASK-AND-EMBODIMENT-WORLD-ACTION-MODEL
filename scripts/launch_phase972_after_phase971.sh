#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
P971="$ROOT/results/phase971_rlbench_open_fridge_forward_only_selection"
P972="$ROOT/results/phase972_rlbench_open_fridge_forward_only_replication"
cd "$ROOT"

while [[ ! -f "$P971/summary.json" ]]; do sleep 2; done
/root/miniconda3/envs/libero/bin/python scripts/compare_phase971_open_fridge_forward_only_selection.py \
  > "$P971/paired_summary.console.log" 2>&1
if ! /root/miniconda3/envs/libero/bin/python - <<'PY'
import json
from pathlib import Path
p = Path('/root/blockdata/SparseRoute-WAM-Paper/results/phase971_rlbench_open_fridge_forward_only_selection/paired_summary.json')
raise SystemExit(0 if json.loads(p.read_text())['accepted_for_replication_gate'] else 1)
PY
then
  exit 0
fi

/root/miniconda3/envs/libero/bin/python -u scripts/run_phase898_rlbench_open_fridge_forward_only.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out "$P972" --parallel 2 --port-base 45300 --display-base 29300 \
  > results/phase972_supervisor.log 2>&1
/root/miniconda3/envs/libero/bin/python scripts/compare_phase972_open_fridge_forward_only_replication.py \
  > "$P972/paired_summary.console.log" 2>&1

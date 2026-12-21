#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
PROGRESS_ROOT="$ROOT/results/phase512_rlbench_trainonly_weak5_observation_progress"
OUT="$ROOT/results/phase513_rlbench_trainonly_observation_progress_gate"
ADAPTER="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

while [[ $(find "$PROGRESS_ROOT" -mindepth 2 -maxdepth 2 -name summary.json -type f 2>/dev/null | wc -l) -lt 3 ]]; do
  sleep 30
done

BEST_CHECKPOINT=$(
  "$PYTHON" -c '
import json
from pathlib import Path
root = Path("/root/blockdata/SparseRoute-WAM-Paper/results/phase512_rlbench_trainonly_weak5_observation_progress")
rows = []
for summary in sorted(root.glob("seed_*/summary.json")):
    payload = json.loads(summary.read_text())
    rows.append((float(payload["best_macro_mae"]), summary.parent / "route_best.pt"))
if len(rows) != 3:
    raise RuntimeError(f"expected three Phase512 summaries, found {len(rows)}")
print(min(rows, key=lambda row: row[0])[1])
'
)

export EIWAM_PHASE513_PROGRESS_CHECKPOINT="$BEST_CHECKPOINT"
mkdir -p "$OUT"
exec "$PYTHON" -u "$ROOT/scripts/run_phase513_rlbench_trainonly_observation_progress_gate.py" \
  --adapter "$ADAPTER" \
  --out "$OUT" \
  --parallel 8 \
  --port-base 28000 \
  --display-base 5300

#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase788_rlbench_put_statebank"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

cd "$PAPER"
/root/miniconda3/envs/libero/bin/python \
  scripts/select_phase786_rlbench_open_fridge_low_contention.py \
  --root results/phase786_rlbench_open_fridge_low_contention \
  > results/phase786_rlbench_open_fridge_low_contention/selection.console.log 2>&1

bash scripts/launch_phase787_rlbench_put_state_bank.sh

/root/miniconda3/envs/libero/bin/python - <<'PY'
import json
from pathlib import Path

path = Path("results/phase787_rlbench_put_state_bank/summary.json")
payload = json.loads(path.read_text())
assert payload["verified"] is True
assert payload["verified_entries"] == 8
assert payload["official_validation_used"] is False
assert payload["sealed_test_used"] is False
PY

mkdir -p "$OUT"
/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase788_rlbench_put_statebank_baseline.py \
  --adapter "$ADAPTER" --out "$OUT/baseline" --parallel 2 \
  --port-base 49800 --display-base 11400

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase788_rlbench_put_statebank_sparse_body.py \
  --adapter "$ADAPTER" --out "$OUT/sparse_body" --parallel 2 \
  --port-base 49900 --display-base 11500

/root/miniconda3/envs/libero/bin/python \
  scripts/select_phase788_rlbench_put_statebank.py --root "$OUT" \
  > "$OUT/selection.console.log" 2>&1

bash scripts/launch_phase789_then_phase790.sh

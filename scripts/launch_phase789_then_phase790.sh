#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase790_rlbench_plug_statebank"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

cd "$PAPER"
bash scripts/launch_phase789_rlbench_plug_state_bank.sh

/root/miniconda3/envs/libero/bin/python - <<'PY'
import json
from pathlib import Path

path = Path("results/phase789_rlbench_plug_state_bank/summary.json")
payload = json.loads(path.read_text())
assert payload["task"] == "plug_charger_in_power_supply"
assert payload["verified"] is True
assert payload["verified_entries"] == 8
assert payload["official_validation_used"] is False
assert payload["sealed_test_used"] is False
PY

mkdir -p "$OUT"
/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase790_rlbench_plug_statebank_baseline.py \
  --adapter "$ADAPTER" --out "$OUT/baseline" --parallel 1 \
  --port-base 50000 --display-base 11800

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase790_rlbench_plug_statebank_wiggle2d.py \
  --adapter "$ADAPTER" --out "$OUT/wiggle2d" --parallel 1 \
  --port-base 50100 --display-base 11900

/root/miniconda3/envs/libero/bin/python \
  scripts/select_phase790_rlbench_plug_statebank.py --root "$OUT" \
  > "$OUT/selection.console.log" 2>&1

# If the first PutUmbrella candidate did not clear its paired zero-regression
# gate, test the orthogonal scene-conditioned settled-release route next.
if /root/miniconda3/envs/libero/bin/python - <<'PY'
import json
from pathlib import Path

decision = json.loads(
    Path("results/phase788_rlbench_put_statebank/decision.json").read_text()
)
raise SystemExit(0 if not decision["accepted"] else 1)
PY
then
  if [[ ! -f results/phase791_rlbench_put_statebank/decision.json ]]; then
    bash scripts/launch_phase791_rlbench_put_statebank.sh
  fi
fi

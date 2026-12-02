#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
GATE="$PAPER/results/phase937_rlbench_open_fridge_route_outcome_gate"
OUT="$PAPER/results/phase938_rlbench_strict_composite_v29_outcome_router"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

mkdir -p "$OUT"
exec 9>"$OUT/runner.lock"
if ! flock -n 9; then
  exit 0
fi
while [[ ! -f "$GATE/summary.json" ]]; do
  if [[ -f "$GATE/no_candidate.txt" || -f "$GATE/blocked.txt" ]]; then
    printf '%s\n' "No gate-improving candidate; full composite was not run." >"$OUT/no_candidate.txt"
    exit 0
  fi
  sleep 20
done

gain=$("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(int(d["successes"] >= 6 and d["errors"] == 0))' "$GATE/summary.json")
if [[ "$gain" != "1" ]]; then
  printf '%s\n' "Outcome router did not exceed the accepted 5/8 OpenFridge gate." >"$OUT/no_candidate.txt"
  exit 0
fi

cd "$PAPER"
"$PY" -u scripts/run_phase938_rlbench_strict_composite_v29_outcome_router.py \
  --adapter "$ADAPTER" \
  --out "$OUT" \
  --parallel 2 \
  --port-base 44300 \
  --display-base 28300 \
  >"$OUT/launcher.log" 2>&1

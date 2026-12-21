#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
TRAIN="$PAPER/results/phase936_rlbench_open_fridge_route_outcome_scorer"
OUT="$PAPER/results/phase937_rlbench_open_fridge_route_outcome_gate"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

mkdir -p "$OUT"
exec 9>"$OUT/runner.lock"
if ! flock -n 9; then
  exit 0
fi
while [[ ! -f "$TRAIN/train_complete.txt" ]]; do
  if [[ -f "$TRAIN/blocked.txt" ]]; then
    cp "$TRAIN/blocked.txt" "$OUT/blocked.txt"
    exit 2
  fi
  sleep 20
done

gain=$("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); s=d["selection"]["selected"]; improved=(s["top1_successes"] > s["baseline_successes"] or (s["top1_successes"] == s["baseline_successes"] and s["mean_selected_quality"] > s["mean_baseline_quality"] + 0.02)); print(int(improved and s["selected_blend_alpha"] > 0.0))' "$TRAIN/route_outcome_best.summary.json")
if [[ "$gain" != "1" ]]; then
  printf '%s\n' "CV found no route-selection gain; gate was not touched." >"$OUT/no_candidate.txt"
  exit 0
fi

cd "$PAPER"
"$PY" -u scripts/run_phase937_rlbench_open_fridge_outcome_gate.py \
  --adapter "$ADAPTER" \
  --out "$OUT" \
  --parallel 1 \
  --port-base 44100 \
  --display-base 28100 \
  >"$OUT/launcher.log" 2>&1

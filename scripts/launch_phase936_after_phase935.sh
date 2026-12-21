#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
COLLECTION="$PAPER/results/phase935_rlbench_open_fridge_route_outcomes"
OUT="$PAPER/results/phase936_rlbench_open_fridge_route_outcome_scorer"

mkdir -p "$OUT"
exec 9>"$OUT/runner.lock"
if ! flock -n 9; then
  exit 0
fi

while [[ ! -f "$COLLECTION/collection_complete.txt" ]]; do
  if ! pgrep -f '[l]aunch_phase935_open_fridge_route_outcomes.sh' >/dev/null; then
    printf '%s\n' "phase935 exited without collection_complete.txt" >"$OUT/blocked.txt"
    exit 2
  fi
  sleep 20
done

cd "$PAPER"
PYTHONPATH="$PAPER/src${PYTHONPATH:+:$PYTHONPATH}" \
  "$PY" -u scripts/train_phase936_rlbench_route_outcome_scorer.py \
  --results "$COLLECTION" \
  --trajectory-root "$PAPER/data/rlbench_mt15_rgbd_pilot" \
  --output "$OUT/route_outcome_best.pt" \
  >"$OUT/train.log" 2>&1
date -Iseconds >"$OUT/train_complete.txt"

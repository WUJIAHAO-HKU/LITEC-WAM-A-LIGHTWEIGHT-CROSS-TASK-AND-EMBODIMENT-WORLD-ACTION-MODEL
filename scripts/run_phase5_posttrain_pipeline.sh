#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
RESULTS="$ROOT/results"

exec 9>"$RESULTS/phase5_posttrain_pipeline.lock"
if ! flock -n 9; then
  echo "phase5 posttrain pipeline already running"
  exit 0
fi

expected_ready() {
  local count=0 seed kind directory
  for seed in 20260830 20260831 20260832 20260833 20260834; do
    for kind in sparse dense; do
      directory="$RESULTS/phase5_formal_dualview_${kind}_100k_windows_seed${seed}"
      if test -s "$directory/result.json" && \
         test -s "$directory/openloop_test512.json" && \
         test -s "$directory/model_final.pt"; then
        count=$((count + 1))
      fi
    done
  done
  test "$count" -eq 10
}

while ! expected_ready; do
  if ! kill -0 42786 2>/dev/null && ! kill -0 42787 2>/dev/null; then
    echo "training supervisors exited before all 10 runs completed" >&2
    exit 1
  fi
  sleep 30
done

"$PY" "$ROOT/scripts/aggregate_phase5_multiseed.py" \
  --results-root "$RESULTS" \
  --output "$RESULTS/phase5_multiseed_openloop_summary.json"

"$ROOT/scripts/run_phase5_multiseed_closedloop_n1.sh"

"$PY" "$ROOT/scripts/aggregate_phase5_closedloop.py" \
  --results-root "$RESULTS" \
  --output "$RESULTS/phase5_multiseed_closedloop_summary.json"

echo "phase5 posttrain pipeline complete"

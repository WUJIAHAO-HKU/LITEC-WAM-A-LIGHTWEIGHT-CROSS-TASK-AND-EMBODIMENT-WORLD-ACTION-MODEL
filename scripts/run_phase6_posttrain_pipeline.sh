#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
RESULTS="$ROOT/results"
exec 9>"$RESULTS/phase6_posttrain_pipeline.lock"
if ! flock -n 9; then echo "phase6 posttrain pipeline already running"; exit 0; fi

ready() {
  local count=0 seed variant hidden d
  for seed in 20260829 20260830 20260831 20260832 20260833 20260834; do
    for variant in total_matched active_matched; do
      if test "$variant" = total_matched; then hidden=776; else hidden=952; fi
      d="$RESULTS/phase6_formal_dualview_sparse_${variant}_h${hidden}_100k_windows_seed${seed}"
      if test -s "$d/result.json" && test -s "$d/openloop_test512.json" && test -s "$d/model_final.pt"; then count=$((count + 1)); fi
    done
  done
  test "$count" -eq 12
}

while ! ready; do
  if ! kill -0 59238 2>/dev/null; then echo "phase6 supervisor exited before all runs completed" >&2; exit 1; fi
  sleep 30
done

"$PY" "$ROOT/scripts/aggregate_phase6_matched_openloop.py" \
  --results-root "$RESULTS" --output "$RESULTS/phase6_matched_openloop_summary.json"
"$ROOT/scripts/run_phase6_matched_closedloop_n1.sh"
"$PY" "$ROOT/scripts/aggregate_phase6_matched_closedloop.py" \
  --results-root "$RESULTS" --output "$RESULTS/phase6_matched_closedloop_summary.json"
echo "phase6 posttrain pipeline complete"

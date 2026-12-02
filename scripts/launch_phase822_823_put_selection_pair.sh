#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
BASELINE="$PAPER/results/phase822_rlbench_put_selection_baseline"
CANDIDATE="$PAPER/results/phase823_rlbench_put_selection_geometry_knn"

mkdir -p "$BASELINE" "$CANDIDATE"
exec 9>"$CANDIDATE/pair.lock"
if ! flock -n 9; then exit 0; fi
cd "$PAPER"

if [[ ! -f "$BASELINE/summary.json" ]]; then
  /root/miniconda3/envs/libero/bin/python -u \
    scripts/run_phase822_rlbench_put_selection_baseline.py \
    --adapter "$ADAPTER" --out "$BASELINE" --parallel 1 \
    --port-base 54600 --display-base 15600
fi
if [[ ! -f "$CANDIDATE/summary.json" ]]; then
  /root/miniconda3/envs/libero/bin/python -u \
    scripts/run_phase823_rlbench_put_selection_geometry_knn.py \
    --adapter "$ADAPTER" --out "$CANDIDATE" --parallel 1 \
    --port-base 54700 --display-base 15700
fi

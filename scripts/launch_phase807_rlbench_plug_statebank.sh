#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase807_rlbench_plug_statebank"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

cd "$PAPER"
mkdir -p "$OUT"
ln -sfn "$PAPER/results/phase790_rlbench_plug_statebank/baseline" "$OUT/baseline"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase807_rlbench_plug_statebank_grasp_ridge.py \
  --adapter "$ADAPTER" --out "$OUT/grasp_ridge" --parallel 2 \
  --port-base 53000 --display-base 14000

/root/miniconda3/envs/libero/bin/python \
  scripts/select_phase807_rlbench_plug_statebank.py --root "$OUT" \
  > "$OUT/selection.console.log" 2>&1

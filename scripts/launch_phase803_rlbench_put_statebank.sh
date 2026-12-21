#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase803_rlbench_put_statebank"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

cd "$PAPER"
mkdir -p "$OUT"
ln -sfn "$PAPER/results/phase788_rlbench_put_statebank/baseline" "$OUT/baseline"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase803_rlbench_put_statebank_endpoint.py \
  --adapter "$ADAPTER" --out "$OUT/endpoint" --parallel 4 \
  --port-base 52200 --display-base 13200

/root/miniconda3/envs/libero/bin/python \
  scripts/select_phase803_rlbench_put_statebank.py --root "$OUT" \
  > "$OUT/selection.console.log" 2>&1

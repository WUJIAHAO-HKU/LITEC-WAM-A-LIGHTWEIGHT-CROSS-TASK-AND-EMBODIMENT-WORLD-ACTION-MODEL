#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase794_rlbench_put_statebank"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

cd "$PAPER"
mkdir -p "$OUT"
ln -sfn "$PAPER/results/phase788_rlbench_put_statebank/baseline" "$OUT/baseline"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase794_rlbench_put_statebank_body_attachment.py \
  --adapter "$ADAPTER" --out "$OUT/body_attachment" --parallel 1 \
  --port-base 50500 --display-base 12300

/root/miniconda3/envs/libero/bin/python \
  scripts/select_phase794_rlbench_put_statebank.py --root "$OUT" \
  > "$OUT/selection.console.log" 2>&1

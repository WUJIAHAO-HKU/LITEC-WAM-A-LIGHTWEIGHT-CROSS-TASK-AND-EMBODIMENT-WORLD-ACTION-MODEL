#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase791_rlbench_put_statebank"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

cd "$PAPER"
mkdir -p "$OUT"

# Reuse the already verified Phase788 baseline; only the candidate is new.
ln -sfn "$PAPER/results/phase788_rlbench_put_statebank/baseline" "$OUT/baseline"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase791_rlbench_put_statebank_scene_settled.py \
  --adapter "$ADAPTER" --out "$OUT/scene_settled" --parallel 2 \
  --port-base 50200 --display-base 12000

/root/miniconda3/envs/libero/bin/python \
  scripts/select_phase791_rlbench_put_statebank.py --root "$OUT" \
  > "$OUT/selection.console.log" 2>&1

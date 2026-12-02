#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
OUT="$PAPER/results/phase817_rlbench_plug_seed72_low_contention_replay"
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

cd "$PAPER"
/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase817_rlbench_plug_seed72_low_contention_replay.py \
  --adapter "$ADAPTER" --out "$OUT" --parallel 1 \
  --port-base 54200 --display-base 15200

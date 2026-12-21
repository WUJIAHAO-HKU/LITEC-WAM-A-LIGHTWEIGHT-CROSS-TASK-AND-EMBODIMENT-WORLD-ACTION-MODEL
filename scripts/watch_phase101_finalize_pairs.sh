#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
ROOT=results/phase101_libero_closed_loop_retention
while [[ ! -s "$ROOT/baseline_reproduction/official_summary.json" \
      || ! -s "$ROOT/rlbench/official_summary.json" \
      || ! -s "$ROOT/arx5/official_summary.json" ]]; do
  sleep 20
done

/root/miniconda3/bin/python scripts/compare_phase101_contemporary_pairs.py \
  --baseline-root "$ROOT/baseline_reproduction" \
  --rlbench-root "$ROOT/rlbench" --arx5-root "$ROOT/arx5" \
  --output "$ROOT/contemporary_paired_summary.json"
touch results/phase101_libero_closed_loop_retention.paired.complete

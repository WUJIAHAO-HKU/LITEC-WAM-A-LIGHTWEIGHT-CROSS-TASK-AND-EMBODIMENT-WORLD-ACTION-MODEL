#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PHASE519="$ROOT/results/phase519_rlbench_visual_outcome_hard_negatives"
PHASE520="$ROOT/results/phase520_rlbench_hard_negative_visual_outcome"

while [[ ! -f "$PHASE519/summary.json" ]]; do
  sleep 10
done

mkdir -p "$PHASE520"
bash "$ROOT/scripts/launch_phase520_rlbench_hard_negative_visual_outcome.sh" \
  > "$PHASE520/launcher.log" 2>&1

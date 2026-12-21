#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
DATA="$ROOT/data/rlbench_mt15_rgbd_put_trainselect_v1"
OUT="$ROOT/results/phase726_rlbench_put_distal_offset"

while kill -0 21580 2>/dev/null; do
  sleep 5
done

mkdir -p "$OUT"
cd "$ROOT"
PYTHONPATH="$ROOT/src:$ROOT/scripts" /root/miniconda3/envs/libero/bin/python \
  scripts/fit_phase726_rlbench_put_distal_offset.py \
  --data-root "$DATA" \
  --output "$OUT/put_distal_offset.npz"

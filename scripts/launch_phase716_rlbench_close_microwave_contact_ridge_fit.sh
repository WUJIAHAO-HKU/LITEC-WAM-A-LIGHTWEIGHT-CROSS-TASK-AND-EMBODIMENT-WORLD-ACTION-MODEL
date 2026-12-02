#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
DATA="$ROOT/data/rlbench_mt15_rgbd_close_microwave_trainselect_v1"
OUT="$ROOT/results/phase716_rlbench_close_microwave_contact_ridge"

while kill -0 6329 2>/dev/null; do
  sleep 5
done

mkdir -p "$OUT"
cd "$ROOT"
PYTHONPATH="$ROOT/src:$ROOT/scripts" /root/miniconda3/envs/libero/bin/python \
  scripts/fit_phase716_rlbench_close_microwave_contact_ridge.py \
  --data-root "$DATA" \
  --output "$OUT/close_microwave_contact_ridge.npz"

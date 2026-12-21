#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
DATA="$ROOT/data/rlbench_mt15_rgbd_plug_trainselect_v1"
OUT="$ROOT/results/phase722_rlbench_plug_carry_offset"

while kill -0 64777 2>/dev/null; do
  sleep 5
done

mkdir -p "$OUT"
cd "$ROOT"
PYTHONPATH="$ROOT/src:$ROOT/scripts" /root/miniconda3/envs/libero/bin/python \
  scripts/fit_phase722_rlbench_plug_carry_offset.py \
  --data-root "$DATA" \
  --output "$OUT/plug_carry_offset.npz"

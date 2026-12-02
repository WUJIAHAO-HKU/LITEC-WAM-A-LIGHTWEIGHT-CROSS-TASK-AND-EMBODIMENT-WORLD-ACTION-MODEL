#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
SOURCE=/tmp/eiwam_close_fridge_cache_source_20260906
CACHE="$ROOT/data/rlbench_mt15_point_cache_g16"
SUMMARY="$ROOT/results/phase661_rlbench_close_fridge_point_cache/summary.json"

mkdir -p "$SOURCE" "$(dirname "$SUMMARY")"
if [[ ! -e "$SOURCE/close_fridge" ]]; then
  ln -s "$ROOT/data/rlbench_mt15_rgbd_pilot/close_fridge" "$SOURCE/close_fridge"
fi
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
if [[ ! -s "$SUMMARY" ]]; then
  "$PYTHON" -u "$ROOT/scripts/precompute_phase125_point_cache.py" \
    --data-root "$SOURCE" --cache-root "$CACHE" --workers 4 --grid-size 16 \
    --expected-episodes 80 --summary "$SUMMARY"
fi
exec bash "$ROOT/scripts/launch_phase661_rlbench_close_fridge_point_route.sh"

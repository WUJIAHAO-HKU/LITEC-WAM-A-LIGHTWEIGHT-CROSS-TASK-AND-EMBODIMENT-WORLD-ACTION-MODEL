#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
P145="${ROOT}/results/phase145_rlbench_rgbd_route11_full90"
OUT="${ROOT}/results/phase146_rlbench_point_cache_route11_full90"
while [[ ! -s "${P145}/summary.json" ]]; do sleep 30; done

cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${OUT}"
/root/miniconda3/envs/libero/bin/python -u scripts/precompute_phase125_point_cache.py \
  --data-root data/rlbench_mt15_rgbd_pilot \
  --cache-root data/rlbench_mt15_point_cache_g16 \
  --workers 16 --grid-size 16 --expected-episodes 990 \
  --summary "${OUT}/summary.json"

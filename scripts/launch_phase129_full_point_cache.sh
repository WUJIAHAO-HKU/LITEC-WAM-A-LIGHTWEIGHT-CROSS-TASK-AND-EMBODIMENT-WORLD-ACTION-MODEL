#!/usr/bin/env bash
set -euo pipefail
ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
while [[ ! -f "${ROOT}/results/phase128_rlbench_rgbd_full90/summary.json" ]]; do sleep 30; done
cd "${ROOT}"; export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p results/phase129_rlbench_point_cache_full90
/root/miniconda3/envs/libero/bin/python -u scripts/precompute_phase125_point_cache.py \
  --data-root data/rlbench_mt15_rgbd_pilot --cache-root data/rlbench_mt15_point_cache_g16 \
  --workers 16 --grid-size 16 --expected-episodes 540 \
  --summary results/phase129_rlbench_point_cache_full90/summary.json

#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
OUT="${ROOT}/results/phase138_rlbench_point_route_v2_pose_frozen_pilot20/point_r256"
mkdir -p "${OUT}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"

exec /root/miniconda3/envs/libero/bin/python -u \
  scripts/train_phase126_rlbench_point_route.py \
  --manifest manifests/rlbench_eiwam_mt15_v1.json \
  --data-root data/rlbench_mt15_rgbd_pilot \
  --point-cache-root data/rlbench_mt15_point_cache_g16 \
  --base-checkpoint results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt \
  --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
  --init-route-checkpoint results/phase126_rlbench_point_route_sweep/point_r256/route_best.pt \
  --warm-pose-gradient-scale 0 \
  --output-dir "${OUT}" \
  --tasks open_box open_microwave open_fridge pick_and_lift \
    plug_charger_in_power_supply toilet_seat_up \
  --train-episodes 16 --total-episodes 20 --horizon 4 --grid-size 16 \
  --rank 256 --point-width 64 --queries 8 --steps 2000 \
  --batch-size 128 --workers 8 --eval-every 200 --learning-rate 2e-4 \
  --gripper-transition-weight 20 --seed 20261956

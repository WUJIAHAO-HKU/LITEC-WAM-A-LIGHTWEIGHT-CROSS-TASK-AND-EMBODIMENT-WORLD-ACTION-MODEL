#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

/root/miniconda3/envs/libero/bin/python -u \
  scripts/train_phase1356_rlbench_plug_spatial_geometry.py \
  --data-root /root/blockdata1/eiwam_rlbench_results/phase1301_rlbench_plug_prong_alignment_train \
  --additional-data-root /root/blockdata1/eiwam_rlbench_results/phase1389_plug_axis_grid_train \
  --out /root/blockdata1/eiwam_rlbench_results/phase1390_plug_axis_grid_spatial_geometry \
  --steps 3000 \
  --contact-balance

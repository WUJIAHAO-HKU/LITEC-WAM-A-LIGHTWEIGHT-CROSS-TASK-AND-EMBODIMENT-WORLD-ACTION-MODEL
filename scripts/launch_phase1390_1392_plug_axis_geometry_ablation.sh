#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
SCRIPT=scripts/train_phase1356_rlbench_plug_spatial_geometry.py
BASE=/root/blockdata1/eiwam_rlbench_results/phase1301_rlbench_plug_prong_alignment_train
AXIS=/root/blockdata1/eiwam_rlbench_results/phase1389_plug_axis_grid_train

mkdir -p /root/blockdata1/eiwam_rlbench_results/phase1390_plug_axis_grid_spatial_geometry
mkdir -p /root/blockdata1/eiwam_rlbench_results/phase1391_plug_axis_grid_unbalanced_ablation
mkdir -p /root/blockdata1/eiwam_rlbench_results/phase1392_plug_axis_grid_factorized_ablation

common=(
  --data-root "$BASE"
  --additional-data-root "$AXIS"
  --steps 3000
  --terminal-max-frames 12
  --maximum-residual-m 0.04
)

"$PY" -u "$SCRIPT" "${common[@]}" \
  --contact-balance \
  --out /root/blockdata1/eiwam_rlbench_results/phase1390_plug_axis_grid_spatial_geometry \
  > /root/blockdata1/eiwam_rlbench_results/phase1390_plug_axis_grid_spatial_geometry/train.log 2>&1 &
pid_balanced=$!

"$PY" -u "$SCRIPT" "${common[@]}" \
  --out /root/blockdata1/eiwam_rlbench_results/phase1391_plug_axis_grid_unbalanced_ablation \
  > /root/blockdata1/eiwam_rlbench_results/phase1391_plug_axis_grid_unbalanced_ablation/train.log 2>&1 &
pid_unbalanced=$!

"$PY" -u "$SCRIPT" "${common[@]}" \
  --contact-balance --factorized \
  --out /root/blockdata1/eiwam_rlbench_results/phase1392_plug_axis_grid_factorized_ablation \
  > /root/blockdata1/eiwam_rlbench_results/phase1392_plug_axis_grid_factorized_ablation/train.log 2>&1 &
pid_factorized=$!

status=0
wait "$pid_balanced" || status=1
wait "$pid_unbalanced" || status=1
wait "$pid_factorized" || status=1
exit "$status"

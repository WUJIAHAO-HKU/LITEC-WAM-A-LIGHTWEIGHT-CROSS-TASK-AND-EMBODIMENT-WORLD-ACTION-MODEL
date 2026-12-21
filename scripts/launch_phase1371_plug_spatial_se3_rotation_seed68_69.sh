#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

export PHASE1304_CONTACT_VARIANT=mixed
export PHASE1304_CONTACT_CHECKPOINT=/root/blockdata1/eiwam_rlbench_results/phase1326_plug_release_pose_contact_weight20/plug_contact_servo.pt
export PHASE1304_CONTACT_GATE_CHECKPOINT=
export PHASE1304_SPATIAL_GEOMETRY_CHECKPOINT=/root/blockdata1/eiwam_rlbench_results/phase1370_plug_spatial_geometry_se3_perturbed_train/plug_spatial_geometry.pt
export PHASE1304_MAX_STEP_M=0.0015
export PHASE1304_MAX_ROTATION_RAD=0.015
export PHASE1304_MAX_TOTAL_M=0.03
export PHASE1304_CONTACT_THRESHOLD=0.99
export PHASE1304_MAX_STEPS=16
export PHASE1304_GEOMETRY_WEIGHT=1.0
export PHASE1304_RELEASE_GEOMETRY_MIN_M=0.0
export PHASE1304_RELEASE_GEOMETRY_MAX_M=0.0
export PHASE1304_CONTACT_CONFIRM_STEPS=2
export PHASE1304_GEOMETRY_TARGET_M=-0.008308291,0.003442105,-0.004937232
export PHASE1304_RELEASE_PROTOTYPE_MAX_ERROR_M=0.004
export PHASE1304_RELEASE_MOTION_MAX_M=0.0
export PHASE1304_RELEASE_ROTATION_MAX_RAD=0.052
export PHASE1304_RELEASE_RELIEF_M=0.0001
export PHASE1304_RELEASE_ADVANCE_M=0.0
export PHASE1304_PROJECT_MOTION_TO_ENDPOINT_AXIS=0
export PHASE1304_PROJECT_MOTION_TO_ROUTE_AXIS=1
export PHASE1304_REQUIRE_CONTACT_ACQUISITION=0
export PHASE1304_RELEASE_ON_CONFIRM=1
export PHASE1304_RELEASE_ON_GEOMETRY_ONLY=1
export PHASE1304_SEEDS=730068,730069

# Diagnostic-only simulator sensors are printed to the log and never enter the
# policy input or release decision.  This may be disabled for the final gate.
export EIWAM_RLBENCH_DEBUG_PLUG_STATE=1

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1304_rlbench_plug_contact_servo_selection.py \
  --adapter /root/blockdata/SparseRoute-WAM-Paper/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out /root/blockdata1/eiwam_rlbench_results/phase1371_plug_spatial_se3_rotation_seed68_69 \
  --parallel 2 \
  --port-base 39100 \
  --display-base 7310

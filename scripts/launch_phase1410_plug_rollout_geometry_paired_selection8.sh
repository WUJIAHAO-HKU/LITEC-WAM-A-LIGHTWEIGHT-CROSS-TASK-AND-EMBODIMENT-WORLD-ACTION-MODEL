#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

export PHASE1304_CONTACT_VARIANT=mixed
export PHASE1304_CONTACT_CHECKPOINT=/root/blockdata1/eiwam_rlbench_results/phase1326_plug_release_pose_contact_weight20/plug_contact_servo.pt
export PHASE1304_CONTACT_GATE_CHECKPOINT=/root/blockdata1/eiwam_rlbench_results/phase1313_plug_contact_acquisition/plug_contact_servo.pt
export PHASE1304_RELEASE_GATE_CHECKPOINT=/root/blockdata1/eiwam_rlbench_results/phase1382_plug_perturbed_contact_gate/plug_contact_servo.pt
export PHASE1304_POST_CONTACT_SPATIAL_GEOMETRY_CHECKPOINT=/root/blockdata1/eiwam_rlbench_results/phase1390_plug_axis_grid_spatial_geometry/plug_spatial_geometry.pt
export PHASE1304_MAX_STEP_M=0.0015
export PHASE1304_MAX_ROTATION_RAD=0.0
export PHASE1304_ROTATION_DEADBAND_RAD=0.0
export PHASE1304_MAX_TOTAL_M=0.03
export PHASE1304_CONTACT_THRESHOLD=0.65
export PHASE1304_RELEASE_THRESHOLD=0.95
export PHASE1304_MAX_STEPS=32
export PHASE1304_GEOMETRY_WEIGHT=1.0
export PHASE1304_POST_CONTACT_GEOMETRY_WEIGHT=1.0
export PHASE1304_TRANSLATION_ROTATION_GATE_RAD=0.0
export PHASE1304_RELEASE_GEOMETRY_MIN_M=0.0
export PHASE1304_RELEASE_GEOMETRY_MAX_M=0.0
export PHASE1304_CONTACT_CONFIRM_STEPS=3
export PHASE1304_POST_CONTACT_MIN_STEPS=4
export PHASE1304_POST_CONTACT_AXIAL_STEP_M=0.0
export PHASE1304_POST_CONTACT_AXIAL_BUDGET_M=0.0
export PHASE1304_POST_CONTACT_DIRECTION_M=0.0,0.0,0.0
export PHASE1304_POST_CONTACT_LATCHED_GEOMETRY=0
export PHASE1304_GEOMETRY_TARGET_M=-0.008308291,0.003442105,-0.004937232
export PHASE1304_RELEASE_PROTOTYPE_MAX_ERROR_M=0.0045
export PHASE1304_RELEASE_MOTION_MAX_M=0.0
export PHASE1304_RELEASE_ROTATION_MAX_RAD=0.0
export PHASE1304_RELEASE_RELIEF_M=0.0
export PHASE1304_RELEASE_ADVANCE_M=0.0
export PHASE1304_PROJECT_MOTION_TO_ENDPOINT_AXIS=0
export PHASE1304_PROJECT_MOTION_TO_ROUTE_AXIS=1
export PHASE1304_REQUIRE_CONTACT_ACQUISITION=0
export PHASE1304_RELEASE_ON_CONFIRM=1
export PHASE1304_RELEASE_ON_GEOMETRY_ONLY=0
export PHASE1304_SEEDS=730064,730065,730066,730067,730068,730069,730070,730071
export EIWAM_RLBENCH_DEBUG_PLUG_STATE=1

run_variant() {
  local checkpoint="$1"
  local out="$2"
  local port="$3"
  local display="$4"
  PHASE1304_SPATIAL_GEOMETRY_CHECKPOINT="$checkpoint" \
    /root/miniconda3/envs/libero/bin/python -u \
      scripts/run_phase1304_rlbench_plug_contact_servo_selection.py \
      --adapter /root/blockdata/SparseRoute-WAM-Paper/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
      --out "$out" \
      --parallel 4 \
      --port-base "$port" \
      --display-base "$display"
}

run_variant \
  /root/blockdata1/eiwam_rlbench_results/phase1370_plug_spatial_geometry_se3_perturbed_train/plug_spatial_geometry.pt \
  /root/blockdata1/eiwam_rlbench_results/phase1410a_plug_phase1370_paired_selection8 \
  43000 7700 > /root/blockdata1/eiwam_rlbench_results/phase1410a.log 2>&1 &
baseline_pid=$!

run_variant \
  /root/blockdata1/eiwam_rlbench_results/phase1409_plug_rollout_geometry_cv/plug_spatial_geometry.pt \
  /root/blockdata1/eiwam_rlbench_results/phase1410b_plug_rollout_geometry_paired_selection8 \
  44000 7800 > /root/blockdata1/eiwam_rlbench_results/phase1410b.log 2>&1 &
candidate_pid=$!

status=0
wait "$baseline_pid" || status=1
wait "$candidate_pid" || status=1
exit "$status"

#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=0
: "${ACTION_SAMPLES_OVERRIDES:?ACTION_SAMPLES_OVERRIDES is required}"
exec "$PY" scripts/serve_sparse_wam_libero_phase37.py \
  --checkpoint results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt \
  --manifest manifests/libero_four_suite_v1_phase_language.json \
  --task-adapter-checkpoint results/phase18_dagger_replay_finetune/s5_lr1e5/model_final.pt \
  --task-adapter-instructions manifests/phase39_phase18_stable_without_book.json \
  --task-adapter-mode isolated_model \
  --secondary-task-adapter-checkpoint results/phase32_contact_breakthrough/full_s800_lr5e6/model_final.pt \
  --secondary-task-adapter-instructions manifests/phase36_phase32_remaining_instructions.json \
  --secondary-task-adapter-mode isolated_model \
  --tertiary-task-adapter-checkpoint results/phase32_contact_breakthrough/flow_s800_lr1e5/model_final.pt \
  --tertiary-task-adapter-instructions manifests/phase32_flow_task0_instructions.json \
  --tertiary-task-adapter-mode isolated_model \
  --quaternary-task-adapter-checkpoint results/phase33_residual_contact/full_s1600_lr5e6/model_final.pt \
  --quaternary-task-adapter-instructions manifests/phase34_phase33_full_stable_instructions.json \
  --quaternary-task-adapter-mode isolated_model \
  --quinary-task-adapter-checkpoint results/phase36_interpolation/spatial7_alpha50/model_final.pt \
  --quinary-task-adapter-instructions manifests/phase36_spatial7_instruction.json \
  --quinary-task-adapter-mode isolated_model \
  --senary-task-adapter-checkpoint results/phase37_true_phase_language/full_s300_w4_lr5e6/model_final.pt \
  --senary-task-adapter-instructions manifests/phase37_book_instruction.json \
  --senary-task-adapter-mode isolated_model \
  --phase-plan-map manifests/phase39_book_phase_plan.json \
  --action-samples-overrides "$ACTION_SAMPLES_OVERRIDES" \
  --gripper-inference-mode flow --minimum-open-calls 4 \
  --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
  --memory-cap-gib 12 --host 127.0.0.1 --port "${PORT:?PORT is required}"

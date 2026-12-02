#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
export PYTHONPATH=src
if [[ -z "${CUDA_VISIBLE_DEVICES+x}" ]]; then
  export CUDA_VISIBLE_DEVICES=0
fi
: "${CHECKPOINT:?CHECKPOINT is required}"
: "${PORT:?PORT is required}"
exec "$PY" scripts/serve_sparse_wam_libero_phase37.py \
  --checkpoint "$CHECKPOINT" \
  --manifest manifests/libero_four_suite_v1_phase_language.json \
  --phase-plan-map manifests/phase39_book_phase_plan.json \
  --action-samples-overrides manifests/phase43_action_samples_overrides.json \
  --gripper-inference-mode flow --minimum-open-calls 4 \
  --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
  --memory-cap-gib 5 --host 127.0.0.1 --port "$PORT"

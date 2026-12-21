#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "usage: $0 CHECKPOINT PORT" >&2
  exit 2
fi
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=0
exec "$PY" scripts/serve_sparse_wam_libero_phase37.py \
  --checkpoint results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt \
  --manifest manifests/libero_four_suite_v1_phase_language.json \
  --task-adapter-checkpoint "$1" \
  --task-adapter-instructions manifests/phase40_object9_instruction.json \
  --task-adapter-mode isolated_model \
  --phase-plan-map manifests/phase40_object9_phase_plan.json \
  --action-samples-overrides manifests/phase18_action_samples_overrides.json \
  --gripper-inference-mode flow --minimum-open-calls 4 \
  --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
  --memory-cap-gib 6 --host 127.0.0.1 --port "$2"

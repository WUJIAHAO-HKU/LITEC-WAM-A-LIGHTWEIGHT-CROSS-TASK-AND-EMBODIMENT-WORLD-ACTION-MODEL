#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo "usage: $0 ACTION_SAMPLES AGGREGATION PORT" >&2
  exit 2
fi
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=0
exec "$PY" scripts/serve_sparse_wam_libero_phase37.py \
  --checkpoint results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt \
  --manifest manifests/libero_four_suite_v1_phase_language.json \
  --task-adapter-checkpoint results/phase18_dagger_replay_finetune/s5_lr1e5/model_final.pt \
  --task-adapter-instructions manifests/phase40_object9_instruction.json \
  --task-adapter-mode isolated_model \
  --gripper-inference-mode flow --minimum-open-calls 4 \
  --flow-steps 12 --action-commit-steps 1 \
  --action-samples "$1" --action-aggregation "$2" \
  --memory-cap-gib 6 --host 127.0.0.1 --port "$3"

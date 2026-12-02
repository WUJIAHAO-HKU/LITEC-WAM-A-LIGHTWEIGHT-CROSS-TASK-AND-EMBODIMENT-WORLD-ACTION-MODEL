#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
TRAIN_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
ENV_PY="$ROOT/envs/libero/bin/python"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
CHECKPOINT="$ROOT/results/phase13_four_suite_action_history_w0p02_h776_seed20260834/model_final.pt"
OUT="$ROOT/results/phase13_action_history_minopen4_samples3_flow12_seed20260834_state0"
PORT=14240
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval
mkdir -p "$OUT"
"$TRAIN_PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
  --checkpoint "$CHECKPOINT" --manifest "$MANIFEST" \
  --gripper-inference-mode flow --minimum-open-calls 4 \
  --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
  --port "$PORT" --memory-cap-gib 20 >"$OUT/server.log" 2>&1 &
server_pid=$!
cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
trap cleanup EXIT
ready=0
for _ in $(seq 1 120); do
  if grep -q '"ready": true' "$OUT/server.log"; then ready=1; break; fi
  if ! kill -0 "$server_pid" 2>/dev/null; then break; fi
  sleep 1
done
test "$ready" -eq 1
"$ENV_PY" "$ROOT/scripts/run_wam_libero_eval.py" \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --num-trials 1 --initial-state-indices 0 --max-steps 300 \
  --img-size 64 --use-wrist --host 127.0.0.1 --port "$PORT" \
  --policy-request-timeout 30 --video-limit 0 --no-trace \
  --results-json "$OUT/result.json" \
  --run-name phase13-action-history-minopen4-samples3-flow12-seed20260834-state0 \
  --model-label phase13-action-history-w0p02-h776-seed20260834

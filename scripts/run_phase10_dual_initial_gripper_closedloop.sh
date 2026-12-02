#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
TRAIN_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
ENV_PY="$ROOT/envs/libero/bin/python"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
PRIMARY="$ROOT/results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt"
AUX="$ROOT/results/phase10_startpad4_gripper_w0p2_route0p02_h776_seed20260834/model_final.pt"
OUT="$ROOT/results/phase10_closedloop_dual_phase9_actions_phase10_initialgripper_seed20260834_state0"
PORT=14124
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

mkdir -p "$OUT"
"$TRAIN_PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
  --checkpoint "$PRIMARY" --manifest "$MANIFEST" \
  --gripper-aux-checkpoint "$AUX" --gripper-inference-mode initial_only \
  --port "$PORT" --flow-steps 8 --memory-cap-gib 50 >"$OUT/server.log" 2>&1 &
server_pid=$!
cleanup() {
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
ready=0
for _ in $(seq 1 120); do
  if grep -q '"ready": true' "$OUT/server.log"; then ready=1; break; fi
  sleep 1
done
test "$ready" -eq 1

"$ENV_PY" "$ROOT/scripts/run_wam_libero_eval.py" \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --num-trials 1 --initial-state-indices 0 --max-steps 300 \
  --img-size 64 --use-wrist --host 127.0.0.1 --port "$PORT" \
  --policy-request-timeout 30 --video-limit 0 --no-trace \
  --results-json "$OUT/result.json" \
  --run-name phase10-dual-phase9-actions-phase10-initialgripper-seed20260834-state0 \
  --model-label dual-phase9-actions-phase10-initialgripper-seed20260834

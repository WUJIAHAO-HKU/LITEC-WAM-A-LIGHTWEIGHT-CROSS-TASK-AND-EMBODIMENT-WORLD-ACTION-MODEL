#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
TRAIN_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
ENV_PY="$ROOT/envs/libero/bin/python"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

run_one() {
  local seed="$1" port="$2" checkpoint out server_pid ready
  checkpoint="$ROOT/results/phase9_four_suite_action_route_w0p02_h776_seed${seed}/model_final.pt"
  out="$ROOT/results/phase10_closedloop_phase9_minopen24_seed${seed}_state0"
  mkdir -p "$out"
  "$TRAIN_PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$checkpoint" --manifest "$MANIFEST" \
    --gripper-inference-mode flow --minimum-open-calls 24 \
    --port "$port" --flow-steps 8 --memory-cap-gib 50 >"$out/server.log" 2>&1 &
  server_pid=$!
  cleanup() {
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  }
  trap cleanup EXIT
  ready=0
  for _ in $(seq 1 120); do
    if grep -q '"ready": true' "$out/server.log"; then ready=1; break; fi
    sleep 1
  done
  test "$ready" -eq 1
  "$ENV_PY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial libero_object libero_goal libero_10 \
    --num-trials 1 --initial-state-indices 0 --max-steps 300 \
    --img-size 64 --use-wrist --host 127.0.0.1 --port "$port" \
    --policy-request-timeout 30 --video-limit 0 --no-trace \
    --results-json "$out/result.json" \
    --run-name "phase10-phase9-minopen24-seed${seed}-state0" \
    --model-label "phase9-w0p02-h776-minopen24-seed${seed}"
  cleanup
  trap - EXIT
}

pids=(); index=0
for seed in 20260835 20260836 20260837; do
  run_one "$seed" "$((14131 + index))" & pids+=("$!")
  index=$((index + 1))
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"

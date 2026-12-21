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

weights=(0.2 0.5)

for weight in "${weights[@]}"; do
  tag="${weight/./p}"
  train="$ROOT/results/phase10_startpad4_gripper_w${tag}_route0p02_h776_seed20260834"
  while ! test -s "$train/openloop_test512.json"; do
    if ! pgrep -f "phase10_startpad4_gripper_w${tag}_route0p02_h776_seed20260834.*train_libero_short.py" >/dev/null \
       && ! pgrep -f run_phase10_startpad_gripper_screen.sh >/dev/null; then
      echo "Phase10 training ended without $train/openloop_test512.json" >&2
      exit 1
    fi
    sleep 15
  done
done

run_initial_eval() {
  local weight="$1" tag train
  tag="${weight/./p}"
  train="$ROOT/results/phase10_startpad4_gripper_w${tag}_route0p02_h776_seed20260834"
  "$TRAIN_PY" "$ROOT/scripts/evaluate_libero_open_loop.py" \
    --manifest "$MANIFEST" --checkpoint "$train/model_final.pt" \
    --output "$train/openloop_initial512_seed0.json" --split test \
    --max-windows 512 --batch-size 8 --flow-steps 8 --seed 0 \
    --initial-windows-only --memory-cap-gib 50
}

run_initial_eval 0.2 & initial_a=$!
run_initial_eval 0.5 & initial_b=$!
wait "$initial_a"
wait "$initial_b"

run_closedloop() {
  local weight="$1" port="$2" tag train out server_pid ready
  tag="${weight/./p}"
  train="$ROOT/results/phase10_startpad4_gripper_w${tag}_route0p02_h776_seed20260834"
  out="$ROOT/results/phase10_closedloop_startpad4_gripper_w${tag}_route0p02_h776_seed20260834_state0"
  mkdir -p "$out"
  if test -s "$out/result.json" && grep -q '"status": "completed"' "$out/result.json"; then
    return 0
  fi

  "$TRAIN_PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$train/model_final.pt" --manifest "$MANIFEST" \
    --port "$port" --flow-steps 8 --memory-cap-gib 50 \
    >"$out/server.log" 2>&1 &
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
    --run-name "phase10-startpad4-gripper-w${tag}-seed20260834-state0" \
    --model-label "startpad4-gripper-w${tag}-route0p02-h776-seed20260834"
  cleanup
  trap - EXIT
}

run_closedloop 0.2 14120 & closed_a=$!
run_closedloop 0.5 14121 & closed_b=$!
failed=0
wait "$closed_a" || failed=1
wait "$closed_b" || failed=1
exit "$failed"

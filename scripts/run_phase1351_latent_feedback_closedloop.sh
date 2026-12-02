#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
SERVER_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL_PY="$ROOT/envs/libero/bin/python"
BASE="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed20260829/model_final.pt"
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
LATENT="$ROOT/results/phase1350_latent_feedback_latent_seed20260829/adapter_final.pt"
ZERO="$ROOT/results/phase1350_latent_feedback_zero_seed20260829/adapter_final.pt"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

run_one() {
  local variant="$1" port="$2" adapter="${3:-}" mode="${4:-}" out
  out="$ROOT/results/phase1351_latent_feedback_closedloop_${variant}_seed20260829"
  mkdir -p "$out"
  local adapter_args=()
  if [[ -n "$adapter" ]]; then
    adapter_args+=(--latent-feedback-checkpoint "$adapter" --latent-feedback-mode "$mode")
  fi
  "$SERVER_PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$BASE" --manifest "$MANIFEST" --port "$port" \
    --flow-steps 8 --gripper-inference-mode flow --deterministic-inference \
    --memory-cap-gib 50 "${adapter_args[@]}" >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
  trap cleanup EXIT
  local ready=0
  for _ in $(seq 1 120); do
    if grep -q '"ready": true' "$out/server.log"; then ready=1; break; fi
    if ! kill -0 "$server_pid" 2>/dev/null; then cat "$out/server.log" >&2; return 1; fi
    sleep 1
  done
  test "$ready" -eq 1
  "$EVAL_PY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial libero_object --num-trials 3 \
    --initial-state-indices 1 2 3 --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$port" --policy-request-timeout 60 \
    --policy-seed 20260829 --video-limit 0 --no-trace \
    --results-json "$out/result.json" \
    --run-name "phase1351-${variant}" --model-label "${variant}"
  cleanup
  trap - EXIT
}

test -s "$LATENT"
test -s "$ZERO"
pids=()
run_one baseline 18350 & pids+=("$!")
run_one context_residual 18351 "$ZERO" zero & pids+=("$!")
run_one latent_feedback 18352 "$LATENT" latent & pids+=("$!")
run_one latent_zeroed 18353 "$LATENT" zero & pids+=("$!")
run_one latent_shuffled 18354 "$LATENT" shuffled & pids+=("$!")

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
exit "$failed"

#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
SERVER_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL_PY="$ROOT/envs/libero/bin/python"
BASE="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed20260829/model_final.pt"
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
CONTEXT="$ROOT/results/phase1350_latent_feedback_zero_seed20260829/adapter_final.pt"
WORLD="$ROOT/results/phase1360_world_innovation_latent_seed20260829/adapter_final.pt"
BIAS="$ROOT/results/phase1360_world_innovation_zero_seed20260829/adapter_final.pt"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
export LIBERO_CONFIG_PATH="$ROOT/config/libero" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

run_one() {
  local variant="$1" adapter="$2" mode="$3" port="$4" out
  out="$ROOT/results/phase1361_world_innovation_${variant}_seed20260829"; mkdir -p "$out"
  "$SERVER_PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$BASE" --manifest "$MANIFEST" --port "$port" --flow-steps 8 \
    --gripper-inference-mode flow --deterministic-inference --memory-cap-gib 50 \
    --latent-feedback-checkpoint "$CONTEXT" --latent-feedback-mode zero \
    --world-innovation-checkpoint "$adapter" --world-innovation-mode "$mode" \
    >"$out/server.log" 2>&1 &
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
    --suites libero_spatial libero_object --num-trials 3 --initial-state-indices 1 2 3 \
    --max-steps 300 --img-size 64 --use-wrist --host 127.0.0.1 --port "$port" \
    --policy-request-timeout 60 --policy-seed 20260829 --video-limit 0 --no-trace \
    --results-json "$out/result.json" --run-name "phase1361-${variant}" --model-label "$variant"
  cleanup; trap - EXIT
}

test -s "$WORLD"; test -s "$BIAS"
pids=()
run_one world "$WORLD" latent 18500 & pids+=("$!")
run_one world_zeroed "$WORLD" zero 18501 & pids+=("$!")
run_one world_shuffled "$WORLD" shuffled 18502 & pids+=("$!")
run_one bias_control "$BIAS" zero 18503 & pids+=("$!")
failed=0; for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
exit "$failed"

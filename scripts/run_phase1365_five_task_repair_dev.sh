#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
MAN="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
BASE="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed20260830/model_final.pt"
CTX="$ROOT/results/phase1362_context_zero_seed20260830/adapter_final.pt"
WORLD="$ROOT/results/phase1362_world_latent_seed20260830/adapter_final.pt"
INST="$ROOT/configs/phase1365_seed30_five_task_instructions.json"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

run_candidate() {
  local name="$1"
  local port="$2"
  local adapter="$ROOT/results/phase1365_seed30_five_task_${name}/model_final.pt"
  local out="$ROOT/results/phase1365_seed30_five_task_${name}_dev"
  mkdir -p "$out"
  "$SPY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$BASE" --manifest "$MAN" --port "$port" --flow-steps 8 \
    --gripper-inference-mode flow --deterministic-inference --memory-cap-gib 16 \
    --latent-feedback-checkpoint "$CTX" --latent-feedback-mode zero \
    --world-innovation-checkpoint "$WORLD" --world-innovation-mode latent \
    --task-adapter-checkpoint "$adapter" --task-adapter-instructions "$INST" \
    --task-adapter-mode checkpoint_diff >"$out/server.log" 2>&1 &
  local server_pid=$!
  local ready=0
  for _ in $(seq 1 120); do
    if grep -q '"ready": true' "$out/server.log"; then ready=1; break; fi
    if ! kill -0 "$server_pid" 2>/dev/null; then cat "$out/server.log"; return 1; fi
    sleep 1
  done
  if [[ "$ready" != 1 ]]; then kill "$server_pid" 2>/dev/null || true; return 1; fi
  "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial --task-ids 1 4 5 7 \
    --num-trials 4 --initial-state-indices 4 5 6 7 --max-steps 300 \
    --img-size 64 --use-wrist --host 127.0.0.1 --port "$port" \
    --policy-request-timeout 60 --policy-seed 20260830 --video-limit 0 --no-trace \
    --results-json "$out/spatial.json" --run-name "phase1365-${name}-dev-spatial" \
    --model-label "$name" >"$out/spatial.log" 2>&1
  "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_object --task-ids 4 \
    --num-trials 4 --initial-state-indices 4 5 6 7 --max-steps 300 \
    --img-size 64 --use-wrist --host 127.0.0.1 --port "$port" \
    --policy-request-timeout 60 --policy-seed 20260830 --video-limit 0 --no-trace \
    --results-json "$out/object.json" --run-name "phase1365-${name}-dev-object" \
    --model-label "$name" >"$out/object.log" 2>&1
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  python3 - "$name" "$out/spatial.json" "$out/object.json" <<'PY'
import json, sys
ok = total = 0
for path in sys.argv[2:]:
    payload = json.load(open(path))
    for suite in ("libero_spatial", "libero_object"):
        for task in payload.get(suite, {}).get("tasks", []):
            ok += task["successes"]
            total += task["trials"]
print("RESULT", sys.argv[1], ok, total, 100.0 * ok / total, flush=True)
PY
}

pids=()
if [[ "${MODE:-language}" == "flow" ]]; then
  run_candidate f_lr1e5 18820 & pids+=("$!")
  run_candidate f_lr3e5 18821 & pids+=("$!")
  run_candidate f_lr1e4 18822 & pids+=("$!")
else
  run_candidate lr1e4 18810 & pids+=("$!")
  run_candidate lr3e4 18811 & pids+=("$!")
  run_candidate lr1e3 18812 & pids+=("$!")
fi
failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
exit "$failed"

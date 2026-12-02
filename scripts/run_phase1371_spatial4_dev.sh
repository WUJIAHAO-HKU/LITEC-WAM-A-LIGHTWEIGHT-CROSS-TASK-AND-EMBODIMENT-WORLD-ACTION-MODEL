#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
MAN="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
BASE="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed20260830/model_final.pt"
CTX="$ROOT/results/phase1362_context_zero_seed20260830/adapter_final.pt"
WORLD="$ROOT/results/phase1362_world_latent_seed20260830/adapter_final.pt"
INST="$ROOT/configs/phase1365_seed30_secondary_drawer_instruction.json"
export PYTHONPATH="$ROOT/src:$ROOT/scripts" LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

run_one() {
  local name="$1" port="$2"
  local adapter="$ROOT/results/phase1371_seed30_spatial4_${name}/model_final.pt"
  local out="$ROOT/results/phase1371_seed30_spatial4_${name}_dev"
  mkdir -p "$out"
  "$SPY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$BASE" --manifest "$MAN" --port "$port" --flow-steps 12 \
    --gripper-inference-mode flow --deterministic-inference --memory-cap-gib 16 \
    --latent-feedback-checkpoint "$CTX" --latent-feedback-mode zero \
    --world-innovation-checkpoint "$WORLD" --world-innovation-mode latent \
    --task-adapter-checkpoint "$adapter" --task-adapter-instructions "$INST" \
    --task-adapter-mode checkpoint_diff >"$out/server.log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 120); do
    grep -q '"ready": true' "$out/server.log" && break
    kill -0 "$pid" 2>/dev/null || { cat "$out/server.log"; return 1; }
    sleep 1
  done
  "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial --task-ids 4 --num-trials 4 \
    --initial-state-indices 24 25 26 27 --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$port" --policy-request-timeout 60 \
    --policy-seed 20260830 --video-limit 0 --no-trace \
    --results-json "$out/result.json" --run-name "phase1371-${name}-dev" \
    --model-label "$name" >"$out/eval.log" 2>&1
  kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
  python3 - "$name" "$out/result.json" <<'PY'
import json, sys
x=json.load(open(sys.argv[2]))["libero_spatial"]["tasks"][0]
print("RESULT",sys.argv[1],x["successes"],x["trials"],x["success_rate"]*100,flush=True)
PY
}
pids=()
run_one flow_lr1e6 18890 & pids+=("$!")
run_one flow_lr3e6 18891 & pids+=("$!")
run_one flow_lr1e5 18892 & pids+=("$!")
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
exit "$failed"


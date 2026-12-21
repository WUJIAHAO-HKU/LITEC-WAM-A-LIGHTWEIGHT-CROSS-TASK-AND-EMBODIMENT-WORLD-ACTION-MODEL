#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
MAN="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
BASE="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed20260830/model_final.pt"
CTX="$ROOT/results/phase1362_context_zero_seed20260830/adapter_final.pt"
WORLD="$ROOT/results/phase1362_world_latent_seed20260830/adapter_final.pt"
export PYTHONPATH="$ROOT/src:$ROOT/scripts" LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval
run_one() {
  local task="$1" port="$2"
  local adapter="$ROOT/results/phase1372_seed30_spatial${task}_flow_lr3e6/model_final.pt"
  local inst="$ROOT/configs/phase1372_seed30_spatial${task}_instruction.json"
  local out="$ROOT/results/phase1372_seed30_spatial${task}_flow_lr3e6_dev"
  mkdir -p "$out"
  "$SPY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$BASE" --manifest "$MAN" --port "$port" --flow-steps 12 \
    --gripper-inference-mode flow --deterministic-inference --memory-cap-gib 18 \
    --latent-feedback-checkpoint "$CTX" --latent-feedback-mode zero \
    --world-innovation-checkpoint "$WORLD" --world-innovation-mode latent \
    --task-adapter-checkpoint "$adapter" --task-adapter-instructions "$inst" \
    --task-adapter-mode checkpoint_diff >"$out/server.log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 120); do
    grep -q '"ready": true' "$out/server.log" && break
    kill -0 "$pid" 2>/dev/null || { cat "$out/server.log"; return 1; }
    sleep 1
  done
  "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial --task-ids "$task" --num-trials 4 \
    --initial-state-indices 28 29 30 31 --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$port" --policy-request-timeout 60 \
    --policy-seed 20260830 --video-limit 0 --no-trace \
    --results-json "$out/result.json" --run-name "phase1372-spatial${task}-dev" \
    --model-label "spatial${task}" >"$out/eval.log" 2>&1
  kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
  python3 - "$task" "$out/result.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[2]))["libero_spatial"]["tasks"][0]
print("RESULT",sys.argv[1],x["successes"],x["trials"],x["success_rate"]*100,flush=True)
PY
}
pids=()
for task in 2 5 8 9; do run_one "$task" "$((18900+task))" & pids+=("$!"); done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
exit "$failed"

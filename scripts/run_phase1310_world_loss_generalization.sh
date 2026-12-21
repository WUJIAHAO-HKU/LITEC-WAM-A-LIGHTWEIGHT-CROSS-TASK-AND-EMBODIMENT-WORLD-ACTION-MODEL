#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
SERVER_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL_PY="$ROOT/envs/libero/bin/python"
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
OUTPUT_TAG=${OUTPUT_TAG:-phase1310_world_loss_generalization}
NUM_TRIALS=${NUM_TRIALS:-4}
STATE_INDICES=${STATE_INDICES:-"1 2 3 4"}
PORT_BASE=${PORT_BASE:-18100}
read -r -a STATE_ARGS <<< "$STATE_INDICES"
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

run_one() {
  local variant="$1" seed="$2" port="$3" checkpoint out
  if [[ "$variant" == world_joint ]]; then
    checkpoint="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed${seed}/model_final.pt"
  else
    checkpoint="$ROOT/results/phase1300_core_ablation_action_only_h776_seed${seed}/model_final.pt"
  fi
  out="$ROOT/results/${OUTPUT_TAG}_${variant}_seed${seed}"
  test -s "$checkpoint"
  mkdir -p "$out"
  if "$SERVER_PY" - "$out/result.json" "$NUM_TRIALS" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    assert sum(len(s["tasks"]) for s in (d["libero_spatial"], d["libero_object"])) == 20
    assert sum(t["trials"] for s in (d["libero_spatial"], d["libero_object"]) for t in s["tasks"]) == 20 * int(sys.argv[2])
except Exception:
    raise SystemExit(1)
PY
  then
    echo "skip completed $variant $seed"
    return 0
  fi

  "$SERVER_PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$checkpoint" --manifest "$MANIFEST" --port "$port" \
    --flow-steps 8 --gripper-inference-mode flow --deterministic-inference \
    --memory-cap-gib 50 >"$out/server.log" 2>&1 &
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
    --suites libero_spatial libero_object --num-trials "$NUM_TRIALS" \
    --initial-state-indices "${STATE_ARGS[@]}" --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$port" --policy-request-timeout 60 \
    --policy-seed "$seed" --video-limit 0 --no-trace \
    --results-json "$out/result.json" \
    --run-name "phase1310-${variant}-seed${seed}" \
    --model-label "world-loss-generalization-${variant}-seed${seed}"
  cleanup
  trap - EXIT
}

pids=(); index=0
for seed in 20260829 20260830 20260831 20260832 20260833 20260834; do
  run_one world_joint "$seed" "$((PORT_BASE + index))" & pids+=("$!"); index=$((index + 1))
  run_one no_world_loss "$seed" "$((PORT_BASE + index))" & pids+=("$!"); index=$((index + 1))
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
exit "$failed"

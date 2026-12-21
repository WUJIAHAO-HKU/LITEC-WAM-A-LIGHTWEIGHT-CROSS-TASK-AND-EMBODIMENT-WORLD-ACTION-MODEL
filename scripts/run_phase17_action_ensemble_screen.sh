#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
TRAIN_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
ENV_PY="$ROOT/envs/libero/bin/python"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
PRIMARY="$ROOT/results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt"
SEED35="$ROOT/results/phase9_four_suite_action_route_w0p02_h776_seed20260835/model_final.pt"
SEED36="$ROOT/results/phase9_four_suite_action_route_w0p02_h776_seed20260836/model_final.pt"
BASE_OUT="$ROOT/results/phase17_action_ensemble_screen_seed20260834_state0"
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval
mkdir -p "$BASE_OUT"

run_candidate() {
  local label=$1 port=$2 secondary=$3 weight=$4 samples=$5
  local out="$BASE_OUT/$label"; mkdir -p "$out"
  "$TRAIN_PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$PRIMARY" --ensemble-checkpoint "$secondary" \
    --ensemble-secondary-weight "$weight" --manifest "$MANIFEST" \
    --gripper-inference-mode flow --flow-steps 12 --minimum-open-calls 4 \
    --action-commit-steps 1 --action-samples "$samples" --action-aggregation mean \
    --port "$port" --memory-cap-gib 20 >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup_candidate() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
  trap cleanup_candidate RETURN
  local ready=0
  for _ in $(seq 1 120); do
    if grep -q '"ready": true' "$out/server.log"; then ready=1; break; fi
    if ! kill -0 "$server_pid" 2>/dev/null; then break; fi
    sleep 1
  done
  test "$ready" -eq 1
  "$ENV_PY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial libero_object libero_goal libero_10 \
    --num-trials 1 --initial-state-indices 0 --max-steps 300 \
    --img-size 64 --use-wrist --host 127.0.0.1 --port "$port" \
    --policy-request-timeout 30 --video-limit 0 --no-trace \
    --results-json "$out/result.json" --run-name "phase17-$label-state0" \
    --model-label "phase17-action-output-ensemble-$label"
}

run_candidate seed36_w25_s1 14280 "$SEED36" 0.25 1 & p1=$!
run_candidate seed36_w25_s2 14281 "$SEED36" 0.25 2 & p2=$!
run_candidate seed36_w50_s2 14282 "$SEED36" 0.50 2 & p3=$!
run_candidate seed35_w25_s2 14283 "$SEED35" 0.25 2 & p4=$!
status=0
for pid in "$p1" "$p2" "$p3" "$p4"; do wait "$pid" || status=1; done

"$ENV_PY" - "$BASE_OUT" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]); rows = []
for path in sorted(root.glob("*/result.json")):
    payload = json.loads(path.read_text())
    suites = {k: v for k, v in payload.items() if k.startswith("libero_")}
    per_suite = {k: sum(int(t["successes"]) for t in v["tasks"]) for k, v in suites.items()}
    successes = sum(per_suite.values())
    rows.append({"candidate": path.parent.name, "successes": successes, "episodes": 40,
                 "success_rate": successes / 40, "suite_successes": per_suite})
summary = {"rows": rows, "complete": len(rows) == 4}
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, sort_keys=True))
PY
exit "$status"

#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
TRAIN_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
ENV_PY="$ROOT/envs/libero/bin/python"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
BASE_OUT="$ROOT/results/phase15_robust_action_history_closedloop_seed20260834_state0"
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval
mkdir -p "$BASE_OUT"

checkpoint_for() {
  case "$1" in
    drop25_noise05) echo "$ROOT/results/phase15_action_history_drop25_noise05_w0p02_h776_seed20260834/model_final.pt" ;;
    drop50_noise10) echo "$ROOT/results/phase15_action_history_drop50_noise10_w0p02_h776_seed20260834/model_final.pt" ;;
    drop75_noise10) echo "$ROOT/results/phase15_action_history_drop75_noise10_w0p02_h776_seed20260834/model_final.pt" ;;
    *) return 2 ;;
  esac
}

run_candidate() {
  local label=$1 port=$2 checkpoint
  checkpoint=$(checkpoint_for "$label")
  while ! test -s "$checkpoint"; do sleep 15; done
  local out="$BASE_OUT/$label"
  mkdir -p "$out"
  "$TRAIN_PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$checkpoint" --manifest "$MANIFEST" \
    --gripper-inference-mode flow --flow-steps 12 --minimum-open-calls 4 \
    --action-commit-steps 1 --action-samples 3 --action-aggregation mean \
    --port "$port" --memory-cap-gib 20 >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup_candidate() {
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  }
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
    --results-json "$out/result.json" \
    --run-name "phase15-$label-seed20260834-state0" \
    --model-label "phase15-action-history-$label-w0p02-h776-seed20260834"
}

run_candidate drop25_noise05 14260 & p1=$!
run_candidate drop50_noise10 14261 & p2=$!
run_candidate drop75_noise10 14262 & p3=$!
status=0
for pid in "$p1" "$p2" "$p3"; do wait "$pid" || status=1; done

"$ENV_PY" - "$BASE_OUT" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
rows = []
for path in sorted(root.glob("*/result.json")):
    payload = json.loads(path.read_text())
    suites = {k: v for k, v in payload.items() if k.startswith("libero_")}
    per_suite = {k: sum(int(t["successes"]) for t in v["tasks"]) for k, v in suites.items()}
    successes = sum(per_suite.values())
    rows.append({
        "candidate": path.parent.name,
        "successes": successes,
        "episodes": 40,
        "success_rate": successes / 40,
        "suite_successes": per_suite,
    })
summary = {"rows": rows, "complete": len(rows) == 3}
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, sort_keys=True))
PY
exit "$status"

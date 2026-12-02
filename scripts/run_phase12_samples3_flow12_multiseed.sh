#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
TRAIN_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
ENV_PY="$ROOT/envs/libero/bin/python"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
BASE_OUT="$ROOT/results/phase12_samples3_flow12_multiseed_state0"
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

mkdir -p "$BASE_OUT"

run_seed() {
  local seed=$1 port=$2
  local checkpoint="$ROOT/results/phase9_four_suite_action_route_w0p02_h776_seed${seed}/model_final.pt"
  local out="$BASE_OUT/seed${seed}"
  mkdir -p "$out"
  "$TRAIN_PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$checkpoint" --manifest "$MANIFEST" \
    --gripper-inference-mode flow --minimum-open-calls 4 \
    --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
    --port "$port" --memory-cap-gib 20 >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup_seed() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
  trap cleanup_seed RETURN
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
    --run-name "phase12-samples3-flow12-seed${seed}-state0" \
    --model-label "phase9-w0p02-h776-minopen4-samples3-flow12-seed${seed}"
}

run_seed 20260835 14220 & p1=$!
run_seed 20260836 14221 & p2=$!
run_seed 20260837 14222 & p3=$!
status=0
for pid in "$p1" "$p2" "$p3"; do wait "$pid" || status=1; done

"$ENV_PY" - "$ROOT" "$BASE_OUT" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
base = pathlib.Path(sys.argv[2])
paths = {
    "20260834": root / "results/phase12_zero_param_combo_screen_seed20260834_state0/samples3_flow12/result.json",
    "20260835": base / "seed20260835/result.json",
    "20260836": base / "seed20260836/result.json",
    "20260837": base / "seed20260837/result.json",
}
rows = []
suite_totals = {}
for seed, path in paths.items():
    payload = json.loads(path.read_text())
    suites = {key: value for key, value in payload.items() if key.startswith("libero_")}
    per_suite = {
        key: sum(task["successes"] for task in value["tasks"])
        for key, value in suites.items()
    }
    successes = sum(per_suite.values())
    episodes = sum(sum(task["trials"] for task in value["tasks"]) for value in suites.values())
    rows.append({"seed": int(seed), "successes": successes, "episodes": episodes, "suite_successes": per_suite})
    for suite, count in per_suite.items():
        suite_totals[suite] = suite_totals.get(suite, 0) + count
total_successes = sum(row["successes"] for row in rows)
total_episodes = sum(row["episodes"] for row in rows)
summary = {
    "method": "phase9_action_route_w0p02_h776_minopen4_samples3_flow12",
    "rows": rows,
    "total_successes": total_successes,
    "total_episodes": total_episodes,
    "success_rate": total_successes / total_episodes,
    "suite_successes": suite_totals,
}
(base / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, sort_keys=True))
PY
exit "$status"

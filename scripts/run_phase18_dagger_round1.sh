#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
TRAIN=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL="$ROOT/envs/libero/bin/python"
BASE_OUT="$ROOT/results/phase18_dagger_round1"
BASE_DATA="$ROOT/data/phase18_dagger_round1"
CHECKPOINT="$ROOT/results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"

rm -rf "$BASE_OUT" "$BASE_DATA"
mkdir -p "$BASE_OUT" "$BASE_DATA"
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

collect_suite() {
  local suite=$1 port=$2
  shift 2
  local out="$BASE_OUT/$suite"
  local data="$BASE_DATA/$suite"
  mkdir -p "$out"
  "$TRAIN" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$CHECKPOINT" --manifest "$MANIFEST" \
    --gripper-inference-mode flow --minimum-open-calls 4 \
    --port "$port" --memory-cap-gib 12 --flow-steps 12 \
    --action-commit-steps 1 --action-samples 3 >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup_server() {
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  }
  trap cleanup_server RETURN
  local ready=0
  for _ in $(seq 1 120); do
    if grep -q 'ready.*true' "$out/server.log"; then ready=1; break; fi
    kill -0 "$server_pid" 2>/dev/null || break
    sleep 1
  done
  test "$ready" -eq 1
  "$EVAL" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites "$suite" --task-ids "$@" \
    --num-trials 2 --initial-state-indices 1 2 --max-steps 300 \
    --img-size 64 --use-wrist --host 127.0.0.1 --port "$port" \
    --policy-request-timeout 60 --video-limit 0 --no-trace \
    --dagger-output "$data" --results-json "$out/result.json" \
    --run-name "phase18-dagger-round1-$suite"
}

collect_suite libero_spatial 14351 0 3 4 7 8 & p1=$!
collect_suite libero_object 14352 0 & p2=$!
collect_suite libero_goal 14353 4 7 9 & p3=$!
collect_suite libero_10 14354 0 1 2 3 4 5 6 7 8 9 & p4=$!

status=0
for pid in "$p1" "$p2" "$p3" "$p4"; do
  wait "$pid" || status=1
done

"$EVAL" - "$BASE_DATA" <<'PY'
import collections
import json
import pathlib
import sys
import numpy as np

root = pathlib.Path(sys.argv[1])
episodes = list(root.glob("*/episodes/*"))
sample_counts = []
phase_counts = collections.Counter()
for episode in episodes:
    actions = np.load(episode / "actions.npy")
    sample_counts.append(int(len(actions)))
    for line in (episode / "progress_labels.jsonl").read_text().splitlines():
        phase_counts[json.loads(line)["controller_phase"]] += 1
print(json.dumps({
    "episodes": len(episodes),
    "samples": sum(sample_counts),
    "min_episode_samples": min(sample_counts, default=0),
    "max_episode_samples": max(sample_counts, default=0),
    "controller_phases": dict(phase_counts),
}, sort_keys=True))
PY
exit "$status"

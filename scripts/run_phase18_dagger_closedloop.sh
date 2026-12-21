#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
TRAIN=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL="$ROOT/envs/libero/bin/python"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
BASE="$ROOT/results/phase18_dagger_closedloop"
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

eval_one() {
  local name=$1 port=$2
  local checkpoint="$ROOT/results/phase18_dagger_finetune/$name/model_final.pt"
  local out="$BASE/$name"
  rm -rf "$out"
  mkdir -p "$out"
  "$TRAIN" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$checkpoint" --manifest "$MANIFEST" \
    --gripper-inference-mode flow --minimum-open-calls 4 \
    --port "$port" --memory-cap-gib 12 --flow-steps 12 \
    --action-commit-steps 1 --action-samples 3 >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup_server() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
  trap cleanup_server RETURN
  local ready=0
  for _ in $(seq 1 120); do
    if grep -q 'ready.*true' "$out/server.log"; then ready=1; break; fi
    kill -0 "$server_pid" 2>/dev/null || break
    sleep 1
  done
  test "$ready" -eq 1
  "$EVAL" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial libero_object libero_goal libero_10 \
    --num-trials 1 --initial-state-indices 0 --max-steps 300 \
    --img-size 64 --use-wrist --host 127.0.0.1 --port "$port" \
    --policy-request-timeout 60 --video-limit 0 --no-trace \
    --results-json "$out/result.json" --run-name "phase18-$name-state0"
}

mkdir -p "$BASE"
eval_one s5_lr1e5 14401 & p1=$!
eval_one s10_lr1e5 14402 & p2=$!
status=0
for pid in "$p1" "$p2"; do wait "$pid" || status=1; done

"$EVAL" - "$BASE" <<'PY'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1]); rows=[]
for p in sorted(root.glob('*/result.json')):
 x=json.loads(p.read_text()); suites={k:v for k,v in x.items() if k.startswith('libero_')}
 rows.append({'name':p.parent.name,'successes':sum(t['successes'] for s in suites.values() for t in s['tasks']),'suites':{k:sum(t['successes'] for t in v['tasks']) for k,v in suites.items()}})
print(json.dumps(rows,sort_keys=True))
PY
exit "$status"

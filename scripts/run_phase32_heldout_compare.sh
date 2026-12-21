#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
SERVER_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL_PY=envs/libero/bin/python
PORT=14436
OUT=results/phase32_heldout_compare
mkdir -p "$OUT/candidate" "$OUT/baseline"
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$SERVER_PY" scripts/serve_sparse_wam_libero_phase32.py \
  --checkpoint results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt \
  --manifest manifests/libero_four_suite_v1_phase_language.json \
  --task-adapter-checkpoint results/phase18_dagger_replay_finetune/s5_lr1e5/model_final.pt \
  --task-adapter-instructions manifests/phase32_phase18_retained_instructions.json \
  --task-adapter-mode isolated_model \
  --secondary-task-adapter-checkpoint results/phase32_contact_breakthrough/full_s800_lr5e6/model_final.pt \
  --secondary-task-adapter-instructions manifests/phase32_full_success_instructions.json \
  --secondary-task-adapter-mode isolated_model \
  --tertiary-task-adapter-checkpoint results/phase32_contact_breakthrough/flow_s800_lr1e5/model_final.pt \
  --tertiary-task-adapter-instructions manifests/phase32_flow_task0_instructions.json \
  --tertiary-task-adapter-mode isolated_model \
  --action-samples-overrides manifests/phase18_action_samples_overrides.json \
  --gripper-inference-mode flow --minimum-open-calls 4 --port "$PORT" \
  --memory-cap-gib 12 --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
  > "$OUT/candidate/server.log" 2>&1 &
SERVER_PID=$!
cleanup() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
for _ in $(seq 1 120); do
  grep -q '"ready": true' "$OUT/candidate/server.log" && break
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -100 "$OUT/candidate/server.log" >&2; exit 1; }
  sleep 0.25
done
grep -q '"ready": true' "$OUT/candidate/server.log"
export PYTHONPATH="src:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export MUJOCO_GL=egl

evaluate_pair() {
  local label=$1 port=$2
  "$EVAL_PY" scripts/run_wam_libero_eval.py --suites libero_spatial --task-ids 0 4 7 \
    --num-trials 3 --initial-state-indices 1 2 3 --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$port" --video-limit 0 --no-trace \
    --results-json "$OUT/$label/spatial.json" --run-name "phase32-heldout-$label"
  "$EVAL_PY" scripts/run_wam_libero_eval.py --suites libero_goal --task-ids 4 5 9 \
    --num-trials 3 --initial-state-indices 1 2 3 --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$port" --video-limit 0 --no-trace \
    --results-json "$OUT/$label/goal.json" --run-name "phase32-heldout-$label"
}

evaluate_pair candidate "$PORT" > "$OUT/candidate/eval.log" 2>&1 &
CANDIDATE_PID=$!
evaluate_pair baseline 14423 > "$OUT/baseline/eval.log" 2>&1 &
BASELINE_PID=$!
status=0
wait "$CANDIDATE_PID" || status=$?
wait "$BASELINE_PID" || status=$?
exit "$status"

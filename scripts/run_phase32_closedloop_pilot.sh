#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
SERVER_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL_PY=envs/libero/bin/python
PORT=14432
OUT=results/phase32_contact_breakthrough/full_closedloop_pilot
mkdir -p "$OUT"

PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$SERVER_PY" scripts/serve_sparse_wam_libero.py \
  --checkpoint results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt \
  --manifest manifests/libero_four_suite_v1_phase_language.json \
  --task-adapter-checkpoint results/phase18_dagger_replay_finetune/s5_lr1e5/model_final.pt \
  --task-adapter-instructions manifests/phase32_phase18_retained_instructions.json \
  --task-adapter-mode checkpoint_diff \
  --secondary-task-adapter-checkpoint results/phase32_contact_breakthrough/full_s800_lr5e6/model_final.pt \
  --secondary-task-adapter-instructions manifests/phase32_contact_breakthrough_instructions.json \
  --secondary-task-adapter-mode checkpoint_diff \
  --action-samples-overrides manifests/phase18_action_samples_overrides.json \
  --gripper-inference-mode flow --minimum-open-calls 4 \
  --port "$PORT" --memory-cap-gib 12 --flow-steps 12 \
  --action-commit-steps 1 --action-samples 3 \
  > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

ready=0
for _ in $(seq 1 120); do
  if grep -q '"ready": true' "$OUT/server.log"; then
    ready=1
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    tail -100 "$OUT/server.log" >&2
    exit 1
  fi
  sleep 0.25
done
test "$ready" = 1

export PYTHONPATH="src:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export MUJOCO_GL=egl

"$EVAL_PY" scripts/run_wam_libero_eval.py \
  --suites libero_spatial --task-ids 0 4 7 --num-trials 1 \
  --initial-state-indices 0 --max-steps 300 --img-size 64 --use-wrist \
  --host 127.0.0.1 --port "$PORT" --video-limit 0 --trace \
  --trace-dir "$OUT/traces_spatial" \
  --results-json "$OUT/spatial.json" --run-name phase32-full-contact-pilot

"$EVAL_PY" scripts/run_wam_libero_eval.py \
  --suites libero_goal --task-ids 4 5 9 --num-trials 1 \
  --initial-state-indices 0 --max-steps 300 --img-size 64 --use-wrist \
  --host 127.0.0.1 --port "$PORT" --video-limit 0 --trace \
  --trace-dir "$OUT/traces_goal" \
  --results-json "$OUT/goal.json" --run-name phase32-full-contact-pilot

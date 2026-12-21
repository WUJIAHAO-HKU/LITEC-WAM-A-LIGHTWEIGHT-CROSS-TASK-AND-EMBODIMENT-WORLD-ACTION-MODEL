#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
OUT=/root/blockdata1/eiwam_paper_ablation/phase1408_clean_task_repair_ablation
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
CHECKPOINT=/root/blockdata1/eiwam_paper_ablation/phase1404_routed_final_ablation/phase52_without_language_row_repair.pt
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

"$SPY" "$ROOT/scripts/serve_sparse_wam_libero_phase37.py" \
  --checkpoint "$CHECKPOINT" \
  --manifest "$ROOT/manifests/libero_four_suite_v1_phase_language.json" \
  --phase-plan-map "$ROOT/manifests/phase39_book_phase_plan.json" \
  --action-samples-overrides "$ROOT/manifests/phase43_action_samples_overrides.json" \
  --gripper-inference-mode flow --minimum-open-calls 4 --flow-steps 12 \
  --action-commit-steps 1 --action-samples 3 --dynamics-top-k-override 2 \
  --memory-cap-gib 16 --host 127.0.0.1 --port 18965 >"$OUT/server.log" 2>&1 &
server_pid=$!
cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
trap cleanup EXIT
for _ in $(seq 1 120); do
  grep -q '"ready": true' "$OUT/server.log" 2>/dev/null && break
  kill -0 "$server_pid" 2>/dev/null || { cat "$OUT/server.log" >&2; exit 1; }
  sleep 1
done
"$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
  --suites libero_spatial --task-ids 0 --num-trials 10 \
  --initial-state-indices 0 1 2 3 4 5 6 7 8 9 --max-steps 300 --img-size 64 \
  --use-wrist --host 127.0.0.1 --port 18965 --video-limit 0 --no-trace \
  --policy-seed 0 --policy-request-timeout 180 --results-json "$OUT/spatial0.json" \
  --run-name phase1408-clean-no-task-repair >"$OUT/spatial0.log" 2>&1
cleanup; trap - EXIT; touch "$OUT/complete"

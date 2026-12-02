#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
OUT=/root/blockdata1/eiwam_paper_ablation/phase1407_world_confidence_probe
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

"$SPY" "$ROOT/scripts/serve_sparse_wam_libero_phase37.py" \
  --checkpoint "$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt" \
  --manifest "$ROOT/manifests/libero_four_suite_v1_phase_language.json" \
  --phase-plan-map "$ROOT/manifests/phase39_book_phase_plan.json" \
  --action-samples-overrides "$ROOT/manifests/phase43_action_samples_overrides.json" \
  --gripper-inference-mode flow --minimum-open-calls 4 --flow-steps 12 \
  --action-commit-steps 1 --action-samples 3 \
  --world-innovation-checkpoint /root/blockdata1/eiwam_paper_ablation/phase1403_direct_world_d0025/adapter_final.pt \
  --world-innovation-mode latent --dynamics-top-k-override 2 --memory-cap-gib 16 \
  --host 127.0.0.1 --port 18964 >"$OUT/server.log" 2>&1 &
server_pid=$!
cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
trap cleanup EXIT
for _ in $(seq 1 120); do
  grep -q '"ready": true' "$OUT/server.log" 2>/dev/null && break
  kill -0 "$server_pid" 2>/dev/null || { cat "$OUT/server.log" >&2; exit 1; }
  sleep 1
done

for state in 1 13; do
  "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial --task-ids 0 --num-trials 1 \
    --initial-state-indices "$state" --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port 18964 --video-limit 0 --trace \
    --trace-dir "$OUT/traces_state${state}" --policy-seed 0 --policy-request-timeout 180 \
    --results-json "$OUT/state${state}.json" --run-name "phase1407-state${state}" \
    >"$OUT/state${state}.log" 2>&1
done
cleanup; trap - EXIT; touch "$OUT/complete"

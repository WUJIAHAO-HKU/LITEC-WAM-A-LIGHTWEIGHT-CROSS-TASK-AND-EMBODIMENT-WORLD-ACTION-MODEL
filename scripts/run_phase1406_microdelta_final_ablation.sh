#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
OUTROOT=/root/blockdata1/eiwam_paper_ablation
OUT="$OUTROOT/phase1406_microdelta_final_ablation"
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
NO_REPAIR="$OUTROOT/phase1404_routed_final_ablation/phase52_without_language_row_repair.pt"
WORLD="$OUTROOT/phase1405_selected_microdelta_world_adapter.pt"
ROUTES="$OUTROOT/phase1405_selected_world_instructions.json"
SELECTION="$OUTROOT/phase1405_microdelta_guard_screen/selection.json"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
SOURCE="$OUTROOT/phase1404_routed_final_ablation"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

while [[ ! -e "$OUTROOT/phase1405_microdelta_selection.complete" ]]; do sleep 10; done
selected="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$SELECTION")"
if [[ "$selected" == baseline ]]; then touch "$OUT/baseline_selected"; exit 3; fi

for variant in full world_zero dense_all no_task_repair; do
  mkdir -p "$OUT/$variant"
  source_variant=world_zero
  [[ "$variant" == no_task_repair ]] && source_variant=no_task_repair
  for name in spatial3 object1 object9 libero10_task5; do
    cp "$SOURCE/$source_variant/${name}.json" "$OUT/$variant/${name}.json"
  done
done

run_variant() {
  local name=$1 port=$2 mode=$3 topk=$4 checkpoint=$5
  local out="$OUT/$name"
  "$SPY" "$ROOT/scripts/serve_sparse_wam_libero_phase37.py" \
    --checkpoint "$checkpoint" --manifest "$MANIFEST" \
    --phase-plan-map "$ROOT/manifests/phase39_book_phase_plan.json" \
    --action-samples-overrides "$ROOT/manifests/phase43_action_samples_overrides.json" \
    --gripper-inference-mode flow --minimum-open-calls 4 \
    --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
    --world-innovation-checkpoint "$WORLD" --world-innovation-mode "$mode" \
    --world-innovation-instructions "$ROUTES" --dynamics-top-k-override "$topk" \
    --memory-cap-gib 16 --host 127.0.0.1 --port "$port" >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
  trap cleanup EXIT
  for _ in $(seq 1 120); do
    grep -q '"ready": true' "$out/server.log" 2>/dev/null && break
    kill -0 "$server_pid" 2>/dev/null || { cat "$out/server.log" >&2; return 1; }
    sleep 1
  done
  "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial --task-ids 0 --num-trials 10 \
    --initial-state-indices 0 1 2 3 4 5 6 7 8 9 --max-steps 300 --img-size 64 \
    --use-wrist --host 127.0.0.1 --port "$port" --video-limit 0 --no-trace \
    --policy-seed 0 --policy-request-timeout 180 --results-json "$out/spatial0.json" \
    --run-name "phase1406-${name}-spatial0" >"$out/spatial0.log" 2>&1
  cleanup; trap - EXIT; touch "$out/complete"
}

pids=()
run_variant full 18960 latent 2 "$BASE" & pids+=("$!")
run_variant world_zero 18961 zero 2 "$BASE" & pids+=("$!")
run_variant dense_all 18962 latent 8 "$BASE" & pids+=("$!")
run_variant no_task_repair 18963 latent 2 "$NO_REPAIR" & pids+=("$!")
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
[[ "$failed" -eq 0 ]]
python3 "$ROOT/scripts/aggregate_phase1401_final_checkpoint_ablation.py" --root "$OUT" --output "$OUT/summary.json"
touch "$OUT/complete"

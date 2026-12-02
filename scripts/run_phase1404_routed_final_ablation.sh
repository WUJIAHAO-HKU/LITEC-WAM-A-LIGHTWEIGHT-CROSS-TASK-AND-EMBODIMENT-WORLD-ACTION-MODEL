#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
OUTROOT=/root/blockdata1/eiwam_paper_ablation
OUT="$OUTROOT/phase1404_routed_final_ablation"
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
PRE_REPAIR="$ROOT/results/phase51_language_isolation/s800_lr2e3/model_final.pt"
NO_REPAIR="$OUT/phase52_without_language_row_repair.pt"
SELECTION="$OUTROOT/phase1403c_hard_negative_world_gate/selection.json"
WORLD="$OUTROOT/phase1403_selected_direct_world_adapter.pt"
ROUTES="$OUTROOT/phase1403_selected_world_instructions.json"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

while [[ ! -e "$OUTROOT/phase1403c_hard_negative_selection.complete" ]]; do sleep 10; done
selected="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$SELECTION")"
if [[ "$selected" == baseline ]]; then
  echo "Development gate selected the frozen baseline; no causal head proceeds to final." >&2
  touch "$OUT/baseline_selected"
  exit 3
fi
[[ -s "$WORLD" && -s "$ROUTES" ]]
touch "$OUT/started"

if [[ ! -s "$NO_REPAIR" ]]; then
  "$SPY" - "$BASE" "$PRE_REPAIR" "$NO_REPAIR" <<'PY'
import sys,torch
final_path,prior_path,output_path=sys.argv[1:]
final=torch.load(final_path,map_location='cpu',weights_only=False)
prior=torch.load(prior_path,map_location='cpu',weights_only=False)
for row in (7,54): final['model']['language_embedding.weight'][row].copy_(prior['model']['language_embedding.weight'][row])
final['ablation']={'kind':'remove_phase52_language_row_repair','rows':[7,54],'changed_scalars':256}
torch.save(final,output_path)
PY
fi

run_variant() {
  local name=$1 port=$2 mode=$3 topk=$4 checkpoint=$5
  local out="$OUT/$name"; mkdir -p "$out"
  "$SPY" "$ROOT/scripts/serve_sparse_wam_libero_phase37.py" \
    --checkpoint "$checkpoint" --manifest "$MANIFEST" \
    --phase-plan-map "$ROOT/manifests/phase39_book_phase_plan.json" \
    --action-samples-overrides "$ROOT/manifests/phase43_action_samples_overrides.json" \
    --gripper-inference-mode flow --minimum-open-calls 4 \
    --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
    --world-innovation-checkpoint "$WORLD" --world-innovation-mode "$mode" \
    --world-innovation-instructions "$ROUTES" \
    --dynamics-top-k-override "$topk" --memory-cap-gib 16 \
    --host 127.0.0.1 --port "$port" >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
  trap cleanup EXIT
  for _ in $(seq 1 120); do
    grep -q '"ready": true' "$out/server.log" 2>/dev/null && break
    kill -0 "$server_pid" 2>/dev/null || { cat "$out/server.log" >&2; return 1; }
    sleep 1
  done
  grep -q '"ready": true' "$out/server.log"
  evaluate() {
    local suite=$1 task=$2 label=$3
    "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
      --suites "$suite" --task-ids "$task" --num-trials 10 \
      --initial-state-indices 0 1 2 3 4 5 6 7 8 9 \
      --max-steps 300 --img-size 64 --use-wrist \
      --host 127.0.0.1 --port "$port" --video-limit 0 --no-trace \
      --policy-seed 0 --policy-request-timeout 180 \
      --results-json "$out/${label}.json" --run-name "phase1404-${name}-${label}" \
      >"$out/${label}.log" 2>&1
  }
  evaluate libero_spatial 0 spatial0
  evaluate libero_spatial 3 spatial3
  evaluate libero_object 1 object1
  evaluate libero_object 9 object9
  evaluate libero_10 5 libero10_task5
  cleanup; trap - EXIT; touch "$out/complete"
}

pids=()
run_variant full 18954 latent 2 "$BASE" & pids+=("$!")
run_variant world_zero 18955 zero 2 "$BASE" & pids+=("$!")
run_variant dense_all 18956 latent 8 "$BASE" & pids+=("$!")
run_variant no_task_repair 18957 latent 2 "$NO_REPAIR" & pids+=("$!")
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
[[ "$failed" -eq 0 ]]
python3 "$ROOT/scripts/aggregate_phase1401_final_checkpoint_ablation.py" \
  --root "$OUT" --output "$OUT/summary.json"
touch "$OUT/complete"

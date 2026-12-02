#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
OUTROOT=/root/blockdata1/eiwam_paper_ablation/phase1401_final_checkpoint_ablation
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
PRE_REPAIR="$ROOT/results/phase51_language_isolation/s800_lr2e3/model_final.pt"
NO_REPAIR="$OUTROOT/phase52_without_language_row_repair.pt"
CONTEXT=/root/blockdata1/eiwam_paper_ablation/phase1400_phase52_context_zero/adapter_final.pt
WORLD=/root/blockdata1/eiwam_paper_ablation/phase1400_selected_world_adapter.pt
INFERENCE_SELECTION=/root/blockdata1/eiwam_paper_ablation/phase1400d_inference_dev_gate/selection.json
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"

read -r FLOW_STEPS ACTION_SAMPLES < <(
  python3 - "$INFERENCE_SELECTION" <<'PY'
import json, sys
config = json.load(open(sys.argv[1]))["selected_config"]
print(config["flow_steps"], config["action_samples"])
PY
)

mkdir -p "$OUTROOT"
touch "$OUTROOT/started"
export PYTHONPATH="$ROOT/src:$ROOT/scripts:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

if [[ ! -s "$NO_REPAIR" ]]; then
  "$SPY" - "$BASE" "$PRE_REPAIR" "$NO_REPAIR" <<'PY'
import sys
import torch

final_path, prior_path, output_path = sys.argv[1:]
final = torch.load(final_path, map_location="cpu", weights_only=False)
prior = torch.load(prior_path, map_location="cpu", weights_only=False)
key = "language_embedding.weight"
for row in (7, 54):
    final["model"][key][row].copy_(prior["model"][key][row])
final["ablation"] = {
    "kind": "remove_phase52_language_row_repair",
    "source_checkpoint": final_path,
    "restored_from": prior_path,
    "rows": [7, 54],
    "changed_scalars": 256,
}
torch.save(final, output_path)
PY
fi

run_variant() {
  local name=$1 port=$2 world_mode=$3 top_k=$4 checkpoint=$5
  local out="$OUTROOT/$name"
  mkdir -p "$out"
  "$SPY" "$ROOT/scripts/serve_sparse_wam_libero_phase37.py" \
    --checkpoint "$checkpoint" --manifest "$MANIFEST" \
    --phase-plan-map "$ROOT/manifests/phase39_book_phase_plan.json" \
    --action-samples-overrides "$ROOT/manifests/phase43_action_samples_overrides.json" \
    --gripper-inference-mode flow --minimum-open-calls 4 \
    --flow-steps "$FLOW_STEPS" --action-commit-steps 1 --action-samples "$ACTION_SAMPLES" \
    --latent-feedback-checkpoint "$CONTEXT" --latent-feedback-mode zero \
    --world-innovation-checkpoint "$WORLD" --world-innovation-mode "$world_mode" \
    --dynamics-top-k-override "$top_k" --memory-cap-gib 16 \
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
      --results-json "$out/${label}.json" \
      --run-name "phase1401-${name}-${label}" >"$out/${label}.log" 2>&1
  }
  evaluate libero_spatial 0 spatial0
  evaluate libero_spatial 3 spatial3
  evaluate libero_object 1 object1
  evaluate libero_object 9 object9
  evaluate libero_10 5 libero10_task5
  cleanup
  trap - EXIT
  touch "$out/complete"
}

pids=()
run_variant full 18941 latent 2 "$BASE" & pids+=("$!")
run_variant world_zero 18942 zero 2 "$BASE" & pids+=("$!")
run_variant dense_all 18943 latent 8 "$BASE" & pids+=("$!")
run_variant no_task_repair 18944 latent 2 "$NO_REPAIR" & pids+=("$!")
failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
[[ "$failed" -eq 0 ]]

python3 "$ROOT/scripts/aggregate_phase1401_final_checkpoint_ablation.py" \
  --root "$OUTROOT" --output "$OUTROOT/summary.json"
touch "$OUTROOT/complete"

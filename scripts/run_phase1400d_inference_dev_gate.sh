#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
OUTROOT=/root/blockdata1/eiwam_paper_ablation
OUT="$OUTROOT/phase1400d_inference_dev_gate"
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
CONTEXT="$OUTROOT/phase1400_phase52_context_zero/adapter_final.pt"
WORLD="$OUTROOT/phase1400_selected_world_adapter.pt"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
mkdir -p "$OUT"
while [[ ! -e "$OUTROOT/phase1400c_selection.complete" ]]; do sleep 10; done

export PYTHONPATH="$ROOT/src:$ROOT/scripts:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

run_candidate() {
  local name=$1 port=$2 flow_steps=$3 samples=$4
  local out="$OUT/$name"; mkdir -p "$out"
  "$SPY" "$ROOT/scripts/serve_sparse_wam_libero_phase37.py" \
    --checkpoint "$BASE" --manifest "$MANIFEST" \
    --phase-plan-map "$ROOT/manifests/phase39_book_phase_plan.json" \
    --action-samples-overrides "$ROOT/manifests/phase43_action_samples_overrides.json" \
    --gripper-inference-mode flow --minimum-open-calls 4 \
    --flow-steps "$flow_steps" --action-commit-steps 1 --action-samples "$samples" \
    --latent-feedback-checkpoint "$CONTEXT" --latent-feedback-mode zero \
    --world-innovation-checkpoint "$WORLD" --world-innovation-mode latent \
    --dynamics-top-k-override 2 --memory-cap-gib 12 --port "$port" \
    >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
  trap cleanup EXIT
  for _ in $(seq 1 120); do
    grep -q '"ready": true' "$out/server.log" 2>/dev/null && break
    kill -0 "$server_pid" 2>/dev/null || { cat "$out/server.log" >&2; return 1; }
    sleep 1
  done
  evaluate() {
    local suite=$1 task=$2 label=$3
    "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
      --suites "$suite" --task-ids "$task" --num-trials 4 \
      --initial-state-indices 14 15 16 17 --max-steps 300 --img-size 64 --use-wrist \
      --host 127.0.0.1 --port "$port" --video-limit 0 --no-trace \
      --policy-seed 0 --policy-request-timeout 180 \
      --results-json "$out/${label}.json" --run-name "phase1400d-${name}-${label}" \
      >"$out/${label}.log" 2>&1
  }
  evaluate libero_spatial 0 spatial0
  evaluate libero_spatial 3 spatial3
  evaluate libero_object 1 object1
  evaluate libero_object 9 object9
  evaluate libero_10 5 libero10_task5
  cleanup; trap - EXIT
}

pids=()
run_candidate f8s3 18948 8 3 & pids+=("$!")
run_candidate f12s3 18949 12 3 & pids+=("$!")
run_candidate f16s3 18950 16 3 & pids+=("$!")
run_candidate f12s5 18951 12 5 & pids+=("$!")
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
[[ "$failed" -eq 0 ]]

python3 - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
configs = {
    "f8s3": {"flow_steps": 8, "action_samples": 3},
    "f12s3": {"flow_steps": 12, "action_samples": 3},
    "f16s3": {"flow_steps": 16, "action_samples": 3},
    "f12s5": {"flow_steps": 12, "action_samples": 5},
}
files = ("spatial0.json", "spatial3.json", "object1.json", "object9.json", "libero10_task5.json")
for name, config in configs.items():
    success = trials = 0
    for filename in files:
        payload = json.loads((root / name / filename).read_text())
        for suite in ("libero_spatial", "libero_object", "libero_10"):
            for task in payload.get(suite, {}).get("tasks", []):
                success += task["successes"]; trials += task["trials"]
    config.update({"successes": success, "trials": trials, "rate": success / trials})
selected = min(
    configs,
    key=lambda name: (
        -configs[name]["successes"],
        configs[name]["flow_steps"] * configs[name]["action_samples"],
        name,
    ),
)
summary = {
    "schema": "ei-wam.phase1400d-inference-dev-selection.v1",
    "selection_states": [14, 15, 16, 17],
    "final_states_sealed": list(range(10)),
    "rows": configs,
    "selected": selected,
    "selected_config": configs[selected],
}
(root / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
touch "$OUTROOT/phase1400d_selection.complete"

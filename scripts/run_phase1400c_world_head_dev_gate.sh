#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
OUTROOT=/root/blockdata1/eiwam_paper_ablation
OUT="$OUTROOT/phase1400c_world_head_dev_gate"
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
CONTEXT="$OUTROOT/phase1400_phase52_context_zero/adapter_final.pt"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
mkdir -p "$OUT"

while [[ ! -e "$OUTROOT/phase1400_training.complete" \
      || ! -e "$OUTROOT/phase1400b_candidates.complete" ]]; do sleep 10; done

export PYTHONPATH="$ROOT/src:$ROOT/scripts:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

run_candidate() {
  local name=$1 port=$2 world=$3
  local out="$OUT/$name"; mkdir -p "$out"
  "$SPY" "$ROOT/scripts/serve_sparse_wam_libero_phase37.py" \
    --checkpoint "$BASE" --manifest "$MANIFEST" \
    --phase-plan-map "$ROOT/manifests/phase39_book_phase_plan.json" \
    --action-samples-overrides "$ROOT/manifests/phase43_action_samples_overrides.json" \
    --gripper-inference-mode flow --minimum-open-calls 4 \
    --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
    --latent-feedback-checkpoint "$CONTEXT" --latent-feedback-mode zero \
    --world-innovation-checkpoint "$world" --world-innovation-mode latent \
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
      --initial-state-indices 10 11 12 13 --max-steps 300 --img-size 64 --use-wrist \
      --host 127.0.0.1 --port "$port" --video-limit 0 --no-trace \
      --policy-seed 0 --policy-request-timeout 180 \
      --results-json "$out/${label}.json" --run-name "phase1400c-${name}-${label}" \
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
run_candidate delta010 18945 "$OUTROOT/phase1400b_phase52_world_delta010/adapter_final.pt" & pids+=("$!")
run_candidate delta025 18946 "$OUTROOT/phase1400_phase52_world_latent/adapter_final.pt" & pids+=("$!")
run_candidate delta040 18947 "$OUTROOT/phase1400b_phase52_world_delta040/adapter_final.pt" & pids+=("$!")
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
[[ "$failed" -eq 0 ]]

python3 - "$OUTROOT" "$OUT" <<'PY'
import json
import shutil
import sys
from pathlib import Path

root, gate = map(Path, sys.argv[1:])
sources = {
    "delta010": root / "phase1400b_phase52_world_delta010",
    "delta025": root / "phase1400_phase52_world_latent",
    "delta040": root / "phase1400b_phase52_world_delta040",
}
files = ("spatial0.json", "spatial3.json", "object1.json", "object9.json", "libero10_task5.json")
rows = {}
for name, source in sources.items():
    success = trials = 0
    for filename in files:
        payload = json.loads((gate / name / filename).read_text())
        for suite in ("libero_spatial", "libero_object", "libero_10"):
            for task in payload.get(suite, {}).get("tasks", []):
                success += task["successes"]; trials += task["trials"]
    train = json.loads((source / "result.json").read_text())
    rows[name] = {
        "successes": success,
        "trials": trials,
        "rate": success / trials,
        "heldout_world_mse": train["metrics"]["world_mse"],
        "adapter": str(source / "adapter_final.pt"),
    }
selected = min(rows, key=lambda name: (-rows[name]["successes"], rows[name]["heldout_world_mse"], name))
destination = root / "phase1400_selected_world_adapter.pt"
shutil.copy2(rows[selected]["adapter"], destination)
summary = {
    "schema": "ei-wam.phase1400c-world-head-dev-selection.v1",
    "selection_states": [10, 11, 12, 13],
    "final_states_sealed": list(range(10)),
    "rows": rows,
    "selected": selected,
    "selected_adapter": str(destination),
}
(gate / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
touch "$OUTROOT/phase1400c_selection.complete"

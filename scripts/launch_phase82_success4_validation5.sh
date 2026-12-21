#!/usr/bin/env bash
# Five-seed development-validation gate for the four tasks that succeeded in
# the locked MT15 seed-740000 smoke. Sealed-test seeds are never selected.
set -euo pipefail

PAPER_ROOT="${PAPER_ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RLBENCH_ROOT="${RLBENCH_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PROTOCOL="${PAPER_ROOT}/manifests/rlbench_eiwam_mt15_v1.json"
OUTPUT_ROOT="${PAPER_ROOT}/results/phase82_rlbench_query_spatial_full10k/eval_validation_success4_seed740000_5"
SEED=740000
EPISODES=5
MAX_STEPS=400

mkdir -p "${OUTPUT_ROOT}/videos" "${RLBENCH_ROOT}/cache/xdg-runtime"
chmod 700 "${RLBENCH_ROOT}/cache/xdg-runtime"

TASKS=(reach_target close_microwave take_umbrella_out_of_umbrella_stand close_fridge)
DISPLAYS=(125 126 127 128)
PORTS=(12740 12741 12743 12744)

launch_task() {
  local task="$1"
  local display_number="$2"
  local port="$3"
  (
    cd "${RLBENCH_ROOT}"
    # shellcheck disable=SC1091
    source env/activate_rlbench.sh
    bash env/start_xorg_headless.sh "${display_number}"
    export DISPLAY=":${display_number}"
    export XDG_RUNTIME_DIR="${RLBENCH_ROOT}/cache/xdg-runtime"
    "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
      --tasks "${task}" \
      --protocol-manifest "${PROTOCOL}" \
      --split validation \
      --episodes-per-variation "${EPISODES}" \
      --seed-base "${SEED}" \
      --max-steps "${MAX_STEPS}" \
      --headless \
      --host 127.0.0.1 \
      --port "${port}" \
      --video-dir "${OUTPUT_ROOT}/videos/${task}" \
      --results-json "${OUTPUT_ROOT}/${task}.json"
  ) >"${OUTPUT_ROOT}/${task}.log" 2>&1 &
}

PIDS=()
for index in "${!TASKS[@]}"; do
  launch_task "${TASKS[$index]}" "${DISPLAYS[$index]}" "${PORTS[$index]}"
  PIDS+=("$!")
done
printf '%s\n' "${PIDS[@]}" >"${OUTPUT_ROOT}/eval.pids"

failed=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done
if [[ "${failed}" -ne 0 ]]; then
  echo "[phase82-success5] one or more task processes failed" >&2
  exit 1
fi

"${RLBENCH_ROOT}/env/conda-prefix/bin/python" - "${OUTPUT_ROOT}" "${TASKS[@]}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
tasks = sys.argv[2:]
payloads = {task: json.loads((root / f"{task}.json").read_text()) for task in tasks}
rollouts = [item for task in tasks for item in payloads[task]["rollouts"]]
summary = {
    "benchmark": "rlbench",
    "protocol": payloads[tasks[0]]["protocol"],
    "protocol_manifest": payloads[tasks[0]]["protocol_manifest"],
    "split": "validation",
    "seed_range": [740000, 740004],
    "episodes_per_task": 5,
    "per_task_success_rate": {
        task: float(sum(item["success"] for item in payloads[task]["rollouts"]) / 5)
        for task in tasks
    },
    "macro_success_rate": float(sum(item["success"] for item in rollouts) / len(rollouts)),
    "rollouts": rollouts,
}
(root / "success4_validation5.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({
    "per_task_success_rate": summary["per_task_success_rate"],
    "macro_success_rate": summary["macro_success_rate"],
}, indent=2))
PY

echo "[phase82-success5] complete: ${OUTPUT_ROOT}/success4_validation5.json"

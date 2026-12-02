#!/usr/bin/env bash
# Development-only A/B smoke for the train-derived gripper-latch route.
set -euo pipefail

PAPER_ROOT="${PAPER_ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RLBENCH_ROOT="${RLBENCH_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PROTOCOL="${PAPER_ROOT}/manifests/rlbench_eiwam_mt15_v1.json"
OUTPUT_ROOT="${PAPER_ROOT}/results/phase83_rlbench_gripper_latch_seed740000"

mkdir -p "${OUTPUT_ROOT}/videos" "${RLBENCH_ROOT}/cache/xdg-runtime"
chmod 700 "${RLBENCH_ROOT}/cache/xdg-runtime"

launch_shard() {
  local shard="$1"
  local display_number="$2"
  local port="$3"
  shift 3
  (
    cd "${RLBENCH_ROOT}"
    # shellcheck disable=SC1091
    source env/activate_rlbench.sh
    bash env/start_xorg_headless.sh "${display_number}"
    export DISPLAY=":${display_number}"
    export XDG_RUNTIME_DIR="${RLBENCH_ROOT}/cache/xdg-runtime"
    "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
      --tasks "$@" \
      --protocol-manifest "${PROTOCOL}" \
      --split validation \
      --episodes-per-variation 1 \
      --seed-base 740000 \
      --max-steps 400 \
      --headless \
      --host 127.0.0.1 \
      --port "${port}" \
      --video-dir "${OUTPUT_ROOT}/videos/shard_${shard}" \
      --results-json "${OUTPUT_ROOT}/shard_${shard}.json"
  ) >"${OUTPUT_ROOT}/shard_${shard}.log" 2>&1 &
}

PIDS=()
launch_shard 0 131 12745 pick_and_lift open_box
PIDS+=("$!")
launch_shard 1 132 12746 open_microwave unplug_charger
PIDS+=("$!")
launch_shard 2 133 12747 toilet_seat_up open_fridge
PIDS+=("$!")
printf '%s\n' "${PIDS[@]}" >"${OUTPUT_ROOT}/eval.pids"

failed=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then failed=1; fi
done
if [[ "${failed}" -ne 0 ]]; then
  echo "[phase83-latch] one or more shards failed" >&2
  exit 1
fi

"${RLBENCH_ROOT}/env/conda-prefix/bin/python" - "${OUTPUT_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
payloads = [json.loads((root / f"shard_{index}.json").read_text()) for index in range(3)]
rollouts = [item for payload in payloads for item in payload["rollouts"]]
summary = {
    "benchmark": "rlbench",
    "protocol": payloads[0]["protocol"],
    "split": "validation",
    "seed": 740000,
    "route": "train-derived task-isolated gripper close latch",
    "test_data_used": False,
    "successes": int(sum(item["success"] for item in rollouts)),
    "episodes": len(rollouts),
    "success_rate": float(sum(item["success"] for item in rollouts) / len(rollouts)),
    "per_task_success_rate": {item["task"]: float(item["success"]) for item in rollouts},
    "rollouts": rollouts,
}
(root / "phase83_gripper_latch_smoke.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({key: summary[key] for key in ("successes", "episodes", "success_rate")}, indent=2))
PY

echo "[phase83-latch] complete"

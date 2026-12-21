#!/usr/bin/env bash
# Run the locked MT15_V1 development-validation seed 740000 in three isolated
# CoppeliaSim processes. This launcher never selects the sealed-test split.
set -euo pipefail

PAPER_ROOT="${PAPER_ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RLBENCH_ROOT="${RLBENCH_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PROTOCOL="${PAPER_ROOT}/manifests/rlbench_eiwam_mt15_v1.json"
OUTPUT_ROOT="${PAPER_ROOT}/results/phase82_rlbench_query_spatial_full10k/eval_validation_smoke/mt15_seed740000"
SEED=740000
MAX_STEPS=400

mkdir -p "${OUTPUT_ROOT}/videos" "${RLBENCH_ROOT}/cache/xdg-runtime"
chmod 700 "${RLBENCH_ROOT}/cache/xdg-runtime"

TASKS_0=(
  reach_target
  close_box
  close_microwave
  plug_charger_in_power_supply
  toilet_seat_down
)
TASKS_1=(
  take_umbrella_out_of_umbrella_stand
  put_umbrella_in_umbrella_stand
  slide_cabinet_open
  close_fridge
  pick_and_lift
)
TASKS_2=(
  open_box
  open_microwave
  unplug_charger
  toilet_seat_up
  open_fridge
)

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
      --seed-base "${SEED}" \
      --max-steps "${MAX_STEPS}" \
      --headless \
      --host 127.0.0.1 \
      --port "${port}" \
      --video-dir "${OUTPUT_ROOT}/videos/shard_${shard}" \
      --results-json "${OUTPUT_ROOT}/shard_${shard}.json"
  ) >"${OUTPUT_ROOT}/shard_${shard}.log" 2>&1 &
}

PIDS=()
launch_shard 0 122 12740 "${TASKS_0[@]}"
PIDS+=("$!")
launch_shard 1 123 12741 "${TASKS_1[@]}"
PIDS+=("$!")
launch_shard 2 124 12742 "${TASKS_2[@]}"
PIDS+=("$!")
printf '%s\n' "${PIDS[@]}" >"${OUTPUT_ROOT}/eval.pids"

failed=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done
if [[ "${failed}" -ne 0 ]]; then
  echo "[phase82-eval] one or more shards failed; inspect ${OUTPUT_ROOT}/shard_*.log" >&2
  exit 1
fi

"${RLBENCH_ROOT}/env/conda-prefix/bin/python" - "${OUTPUT_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
payloads = [json.loads((root / f"shard_{index}.json").read_text()) for index in range(3)]
rollouts = [rollout for payload in payloads for rollout in payload["rollouts"]]
task_rates = {
    name: float(sum(item["success"] for item in rollouts if item["task"] == name)
                / sum(1 for item in rollouts if item["task"] == name))
    for name in dict.fromkeys(item["task"] for item in rollouts)
}
combined = {
    "benchmark": "rlbench",
    "action_mode": payloads[0]["action_mode"],
    "action_dim": payloads[0]["action_dim"],
    "protocol": payloads[0]["protocol"],
    "protocol_manifest": payloads[0]["protocol_manifest"],
    "split": "validation",
    "seed_base": 740000,
    "episodes_per_task": 1,
    "max_steps": 400,
    "overall_mean_success_rate": float(sum(item["success"] for item in rollouts) / len(rollouts)),
    "per_task_success_rate": task_rates,
    "rollouts": rollouts,
}
(root / "mt15_seed740000.json").write_text(json.dumps(combined, indent=2))
print(f"[phase82-eval] overall={combined['overall_mean_success_rate']:.3f}; "
      f"successes={sum(item['success'] for item in rollouts)}/{len(rollouts)}")
PY

echo "[phase82-eval] complete: ${OUTPUT_ROOT}/mt15_seed740000.json"

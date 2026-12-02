#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${PORT:-12751}"
POLICY_PID="${POLICY_PID:-16173}"
DISPLAY_NUMBER="${DISPLAY_NUMBER:-159}"
OUT="${ROOT}/results/phase106_rlbench_keypose_gate_seed740000"
SHARDS="${OUT}/shards"
mkdir -p "${SHARDS}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

policy_cmd="$(ps -p "${POLICY_PID}" -o cmd= || true)"
if [[ "${policy_cmd}" != *"phase105_rlbench_keypose_route_l24_r32/route_best.pt"* \
   || "${policy_cmd}" != *"--port ${PORT}"* ]]; then
  echo "refusing unverified Phase105 policy pid=${POLICY_PID}: ${policy_cmd}" >&2
  exit 3
fi

tasks=(open_box open_microwave toilet_seat_up open_fridge close_box)
for task in "${tasks[@]}"; do
  (
    cd "${RL_ROOT}"
    # shellcheck disable=SC1091
    source env/activate_rlbench.sh
    bash env/start_xorg_headless.sh "${DISPLAY_NUMBER}"
    export DISPLAY=":${DISPLAY_NUMBER}"
    export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
    "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
      --tasks "${task}" \
      --protocol-manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
      --split validation --episodes-per-variation 1 --seed-base 740000 \
      --max-steps 400 --environment-step-timeout-seconds 60 \
      --headless --host 127.0.0.1 --port "${PORT}" \
      --video-dir "${SHARDS}/videos_${task}" \
      --results-json "${SHARDS}/${task}.json"
  ) >"${SHARDS}/${task}.log" 2>&1
done

/root/miniconda3/envs/libero/bin/python \
  "${ROOT}/scripts/merge_phase104_rlbench_task_shards.py" \
  --sources "${SHARDS}/open_box.json" "${SHARDS}/open_microwave.json" \
            "${SHARDS}/toilet_seat_up.json" "${SHARDS}/open_fridge.json" \
            "${SHARDS}/close_box.json" \
  --expected-tasks open_box open_microwave toilet_seat_up open_fridge close_box \
  --expected-seed 740000 \
  --output "${OUT}/phase105_keypose_gate_validation_seed740000.json"

/root/miniconda3/envs/libero/bin/python \
  "${ROOT}/scripts/summarize_rlbench_closed_loop.py" \
  --result "${OUT}/phase105_keypose_gate_validation_seed740000.json" \
  --output "${OUT}/phase105_keypose_gate_validation_seed740000.summary.json"

/root/miniconda3/envs/libero/bin/python - "${OUT}/phase105_keypose_gate_validation_seed740000.summary.json" <<'PY'
import hashlib
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
summary = json.loads(path.read_text())
print(json.dumps({
    "successes": summary["micro_successes"],
    "trials": summary["micro_trials"],
    "errors": summary["errors"],
    "successful_tasks": [
        task for task, values in summary["per_task"].items()
        if values["successes"]
    ],
    "summary_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
}, indent=2))
PY

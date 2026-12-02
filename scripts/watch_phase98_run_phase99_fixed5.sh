#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
P98="${ROOT}/results/phase98_rlbench_multitask_gated"
P98_EVAL="${P98}/eval_validation_seed740000"
P98_RESULT="${P98_EVAL}/results.json"
P99="${ROOT}/results/phase99_rlbench_multitask_gated_fixed5"
PORT="12756"
DISPLAY_NUMBER="169"
mkdir -p "${P99}/videos" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

while true; do
  eval_pid="$(cat "${P98_EVAL}/eval.pid" 2>/dev/null || true)"
  if [[ -f "${P98_RESULT}" ]] && { [[ -z "${eval_pid}" ]] || ! kill -0 "${eval_pid}" 2>/dev/null; }; then
    break
  fi
  sleep 15
done

/root/miniconda3/envs/libero/bin/python \
  "${ROOT}/scripts/summarize_rlbench_closed_loop.py" \
  --result "${P98_RESULT}" --output "${P98_EVAL}/official_summary.json"

mapfile -t TASKS < <(
  /root/miniconda3/envs/libero/bin/python - "${P98_RESULT}" "${P99}/promotion.json" <<'PY'
import json
import pathlib
import sys

source = pathlib.Path(sys.argv[1])
destination = pathlib.Path(sys.argv[2])
result = json.loads(source.read_text())
rollouts = result.get("rollouts", [])
rates = result.get("per_task_success_rate", {})
expected = {
    "close_box", "open_box", "pick_and_lift", "slide_cabinet_open", "toilet_seat_up"
}
if len(rollouts) != 5 or set(rates) != expected:
    raise RuntimeError(
        f"Phase98 is not a complete five-task single-seed result: "
        f"rollouts={len(rollouts)} tasks={sorted(rates)}"
    )
promoted = [task for task in sorted(rates) if float(rates[task]) > 0.0]
payload = {
    "schema": "sparseroute-wam.rlbench-development-promotion.v1",
    "source": str(source),
    "split": result.get("split"),
    "seed_base": result.get("seed_base"),
    "source_episodes_per_task": result.get("episodes_per_task"),
    "source_per_task_success_rate": rates,
    "criterion": "single development rollout success by RLBench official oracle",
    "promoted_tasks": promoted,
    "sealed_test_used": False,
}
destination.write_text(json.dumps(payload, indent=2) + "\n")
for task in promoted:
    print(task)
PY
)

stop_policy() {
  local policy_pid command
  policy_pid="$(cat "${P98}/policy_logs/port_${PORT}.pid" 2>/dev/null || true)"
  command="$(ps -p "${policy_pid}" -o cmd= 2>/dev/null || true)"
  if [[ -z "${policy_pid}" ]] || ! kill -0 "${policy_pid}" 2>/dev/null; then
    return 0
  fi
  if [[ "${command}" == *"phase94_rlbench_multitask_correction_r8/adapter_best.pt"* \
     && "${command}" == *"--port ${PORT}"* ]]; then
    kill "${policy_pid}"
    for _ in $(seq 1 40); do
      if ! kill -0 "${policy_pid}" 2>/dev/null; then break; fi
      sleep 0.25
    done
  else
    echo "refusing to stop unverified Phase98 policy pid=${policy_pid}: ${command}" >&2
    return 3
  fi
}

if [[ "${#TASKS[@]}" -eq 0 ]]; then
  echo "[phase99-skipped] no Phase98 task passed the official single-seed oracle"
  stop_policy
  exit 0
fi

printf '%s\n' "${TASKS[@]}" >"${P99}/promoted_tasks.txt"
echo "[phase99-start] tasks=${TASKS[*]}"
set +e
(
  cd "${RL_ROOT}"
  # shellcheck disable=SC1091
  source env/activate_rlbench.sh
  bash env/start_xorg_headless.sh "${DISPLAY_NUMBER}"
  export DISPLAY=":${DISPLAY_NUMBER}"
  export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
  "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
    --tasks "${TASKS[@]}" \
    --protocol-manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
    --split validation --episodes-per-variation 5 --seed-base 740000 \
    --max-steps 400 --environment-step-timeout-seconds 60 \
    --headless --host 127.0.0.1 --port "${PORT}" \
    --video-dir "${P99}/videos" --results-json "${P99}/results.json"
) >"${P99}/eval.log" 2>&1
status="$?"
set -e
stop_policy
if [[ "${status}" -ne 0 ]]; then
  echo "Phase99 evaluator failed with status ${status}" >&2
  exit "${status}"
fi

/root/miniconda3/envs/libero/bin/python \
  "${ROOT}/scripts/summarize_rlbench_closed_loop.py" \
  --result "${P99}/results.json" --output "${P99}/official_summary.json"

/root/miniconda3/envs/libero/bin/python - "${P99}/results.json" "${#TASKS[@]}" <<'PY'
import json
import pathlib
import sys

result = json.loads(pathlib.Path(sys.argv[1]).read_text())
expected = int(sys.argv[2]) * 5
rollouts = result.get("rollouts", [])
if len(rollouts) != expected:
    raise RuntimeError(f"incomplete Phase99 result: {len(rollouts)} != {expected}")
print(
    "[phase99-terminal] rollouts={} macro_success_rate={} per_task={}".format(
        len(rollouts),
        result["overall_mean_success_rate"],
        json.dumps(result["per_task_success_rate"], sort_keys=True),
    )
)
PY

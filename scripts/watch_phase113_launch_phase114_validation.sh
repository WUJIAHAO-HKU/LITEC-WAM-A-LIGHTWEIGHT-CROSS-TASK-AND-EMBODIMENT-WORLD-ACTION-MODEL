#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
SWEEP_PID="${1:?phase113 sweep pid is required}"
PHASE113="${ROOT}/results/phase113_rlbench_safety_keypose_sweep"
SUMMARY="${PHASE113}/trainheldout_sweep_summary.json"
OUT="${ROOT}/results/phase114_rlbench_selected_keypose_validation"
CHECKPOINT="${ROOT}/results/phase111_rlbench_keypose_capacity_sweep/l12_r128/route_best.pt"
PORT_BASE="${PORT_BASE:-12800}"
DISPLAY_BASE="${DISPLAY_BASE:-230}"
mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

while [[ ! -f "${SUMMARY}" ]]; do
  if ! kill -0 "${SWEEP_PID}" 2>/dev/null; then
    echo "phase113 ended without a summary" >&2
    exit 3
  fi
  sleep 20
done
while kill -0 "${SWEEP_PID}" 2>/dev/null; do sleep 2; done

read -r selected successes errors < <(
  /root/miniconda3/envs/libero/bin/python - "${SUMMARY}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
selected = d.get("selected") or "none"
row = next((r for r in d.get("ranking", []) if r.get("variant") == selected), {})
print(selected, int(row.get("successes", 0)), int(row.get("errors", 999)))
PY
)
if [[ "${selected}" == "none" || "${successes}" -lt 1 || "${errors}" -ne 0 ]]; then
  printf '{"launched":false,"reason":"trainheldout_gate_failed","selected":"%s","successes":%s,"errors":%s}\n' \
    "${selected}" "${successes}" "${errors}" >"${OUT}/gate_status.json"
  exit 0
fi

case "${selected}" in
  s025_c40_m4) scale=0.25; cooldown=40; max_triggers=4 ;;
  s050_c40_m4) scale=0.50; cooldown=40; max_triggers=4 ;;
  s025_c20_m8) scale=0.25; cooldown=20; max_triggers=8 ;;
  s050_c20_m8) scale=0.50; cooldown=20; max_triggers=8 ;;
  *) echo "unknown selected phase113 variant: ${selected}" >&2; exit 4 ;;
esac

mapfile -t tasks < <(
  /root/miniconda3/envs/libero/bin/python - "${PHASE113}/${selected}/trainheldout" <<'PY'
import json, pathlib, sys
for path in sorted(pathlib.Path(sys.argv[1]).glob("*_seed*/*.json")):
    data = json.loads(path.read_text())
    if any(bool(r.get("success")) and not r.get("error") for r in data.get("rollouts", [])):
        print(data.get("tasks", [path.stem])[0])
PY
)
if [[ "${#tasks[@]}" -eq 0 ]]; then
  echo '{"launched":false,"reason":"no_successful_task"}' >"${OUT}/gate_status.json"
  exit 0
fi

policy_pids=()
eval_pids=()
cleanup() {
  for pid in "${policy_pids[@]:-}"; do
    cmd="$(ps -p "${pid}" -o cmd= 2>/dev/null || true)"
    if [[ "${cmd}" == *"run_eiwam_rlbench.py"* && "${cmd}" == *"--keypose-route-max-triggers"* ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT

count=$((5 * ${#tasks[@]}))
for ((i=0; i<count; i++)); do
  port=$((PORT_BASE + i))
  tag="phase114_${selected}"
  "${ROOT}/scripts/launch_phase113_safety_route_server.sh" \
    "${CHECKPOINT}" "${port}" "${scale}" "${cooldown}" "${max_triggers}" "${tag}"
  policy_pids+=("$(cat "${PHASE113}/${tag}/policy_logs/port_${port}.pid")")
done

index=0
for task in "${tasks[@]}"; do
  for offset in 0 1 2 3 4; do
    port=$((PORT_BASE + index))
    display=$((DISPLAY_BASE + index))
    seed=$((740000 + offset))
    pid="${policy_pids[$index]}"
    shard="${OUT}/${selected}/${task}_seed${seed}"
    mkdir -p "${shard}/videos"
    cmd="$(ps -p "${pid}" -o cmd= || true)"
    if [[ "${cmd}" != *"--port ${port}"* \
       || "${cmd}" != *"--keypose-route-limit-scale ${scale}"* \
       || "${cmd}" != *"--keypose-route-max-triggers ${max_triggers}"* ]]; then
      echo "refusing unverified phase114 policy pid=${pid}: ${cmd}" >&2
      exit 5
    fi
    (
      cd "${RL_ROOT}"
      # shellcheck disable=SC1091
      source env/activate_rlbench.sh
      bash env/start_xorg_headless.sh "${display}"
      export DISPLAY=":${display}"
      export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
      "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
        --tasks "${task}" \
        --protocol-manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
        --split validation --episodes-per-variation 1 --seed-base "${seed}" \
        --max-steps 400 --environment-step-timeout-seconds 60 \
        --headless --host 127.0.0.1 --port "${port}" \
        --video-dir "${shard}/videos" --results-json "${shard}/${task}.json"
    ) >"${shard}/evaluator.log" 2>&1 &
    eval_pids+=("$!")
    index=$((index + 1))
  done
done

runner_rc=0
for pid in "${eval_pids[@]}"; do
  if ! wait "${pid}"; then runner_rc=1; fi
done

/root/miniconda3/envs/libero/bin/python - "${OUT}/${selected}" "${selected}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
rollouts = []
for path in sorted(root.glob("*_seed*/*.json")):
    rollouts.extend(json.loads(path.read_text()).get("rollouts", []))
per_task = {}
for rollout in rollouts:
    row = per_task.setdefault(rollout["task"], {"successes": 0, "trials": 0, "errors": 0})
    row["trials"] += 1
    row["successes"] += int(bool(rollout.get("success")))
    row["errors"] += int(bool(rollout.get("error")))
for row in per_task.values():
    row["success_rate"] = row["successes"] / row["trials"] if row["trials"] else 0.0
result = {
    "schema": "sparseroute-wam.rlbench-phase114-fixed-validation.v1",
    "selected_on": "trainheldout",
    "variant": sys.argv[2],
    "split": "validation",
    "sealed_test_used": False,
    "successes": sum(v["successes"] for v in per_task.values()),
    "trials": sum(v["trials"] for v in per_task.values()),
    "errors": sum(v["errors"] for v in per_task.values()),
    "per_task": per_task,
}
result["micro_success_rate"] = result["successes"] / result["trials"] if result["trials"] else 0.0
(root / "validation_summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
PY
exit "${runner_rc}"

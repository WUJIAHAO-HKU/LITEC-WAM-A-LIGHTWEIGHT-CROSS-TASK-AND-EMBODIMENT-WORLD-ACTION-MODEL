#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
CHECKPOINT="${ROOT}/results/phase111_rlbench_keypose_capacity_sweep/l12_r128/route_best.pt"
OUT="${ROOT}/results/phase113_rlbench_safety_keypose_sweep"
PORT_BASE="${PORT_BASE:-12780}"
DISPLAY_BASE="${DISPLAY_BASE:-210}"
SEED_BASE="${SEED_BASE:-730200}"
mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

# All selection happens on train-only variation 0 and independent held-out seeds.
# Fixed validation and sealed test data are not touched by this sweep.
variants=(
  "s025_c40_m4 0.25 40 4"
  "s050_c40_m4 0.50 40 4"
  "s025_c20_m8 0.25 20 8"
  "s050_c20_m8 0.50 20 8"
)
tasks=(open_box open_microwave open_fridge)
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

index=0
for variant in "${variants[@]}"; do
  read -r tag scale cooldown max_triggers <<<"${variant}"
  for task in "${tasks[@]}"; do
    port=$((PORT_BASE + index))
    "${ROOT}/scripts/launch_phase113_safety_route_server.sh" \
      "${CHECKPOINT}" "${port}" "${scale}" "${cooldown}" "${max_triggers}" "${tag}"
    pid_file="${OUT}/${tag}/policy_logs/port_${port}.pid"
    pid="$(cat "${pid_file}")"
    policy_pids+=("${pid}")
    index=$((index + 1))
  done
done

index=0
for variant in "${variants[@]}"; do
  read -r tag scale cooldown max_triggers <<<"${variant}"
  task_index=0
  for task in "${tasks[@]}"; do
    port=$((PORT_BASE + index))
    display=$((DISPLAY_BASE + index))
    seed=$((SEED_BASE + task_index))
    pid="${policy_pids[$index]}"
    shard="${OUT}/${tag}/trainheldout/${task}_seed${seed}"
    mkdir -p "${shard}/videos"
    cmd="$(ps -p "${pid}" -o cmd= || true)"
    if [[ "${cmd}" != *"--port ${port}"* \
       || "${cmd}" != *"--keypose-route-limit-scale ${scale}"* \
       || "${cmd}" != *"--keypose-route-max-triggers ${max_triggers}"* ]]; then
      echo "refusing unverified phase113 policy pid=${pid}: ${cmd}" >&2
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
        --tasks "${task}" --variations 0 \
        --episodes-per-variation 1 --seed-base "${seed}" \
        --max-steps 400 --environment-step-timeout-seconds 60 \
        --headless --host 127.0.0.1 --port "${port}" \
        --video-dir "${shard}/videos" --results-json "${shard}/${task}.json"
    ) >"${shard}/evaluator.log" 2>&1 &
    eval_pids+=("$!")
    index=$((index + 1))
    task_index=$((task_index + 1))
  done
done

runner_rc=0
for pid in "${eval_pids[@]}"; do
  if ! wait "${pid}"; then
    runner_rc=1
  fi
done

/root/miniconda3/envs/libero/bin/python - "${OUT}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
rows = []
for variant in ("s025_c40_m4", "s050_c40_m4", "s025_c20_m8", "s050_c20_m8"):
    rollouts = []
    for path in sorted((root / variant / "trainheldout").glob("*_seed*/*.json")):
        data = json.loads(path.read_text())
        rollouts.extend(data.get("rollouts", []))
    successes = sum(bool(r.get("success")) for r in rollouts)
    errors = sum(bool(r.get("error")) for r in rollouts)
    steps = sum(int(r.get("steps", 400)) for r in rollouts)
    rows.append({
        "variant": variant,
        "successes": successes,
        "trials": len(rollouts),
        "errors": errors,
        "mean_steps": steps / len(rollouts) if rollouts else None,
        "complete": len(rollouts) == 3,
    })
rows.sort(key=lambda r: (-r["successes"], r["errors"], r["mean_steps"] or 1e9, r["variant"]))
result = {
    "schema": "sparseroute-wam.rlbench-phase113-trainheldout-sweep.v1",
    "selection_split": "trainheldout",
    "sealed_validation_used": False,
    "sealed_test_used": False,
    "ranking": rows,
    "selected": rows[0]["variant"] if rows and rows[0]["complete"] else None,
}
(root / "trainheldout_sweep_summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
PY

exit "${runner_rc}"

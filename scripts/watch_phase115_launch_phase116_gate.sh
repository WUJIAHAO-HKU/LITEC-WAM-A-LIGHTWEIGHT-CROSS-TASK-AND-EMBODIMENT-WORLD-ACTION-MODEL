#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PHASE115="${ROOT}/results/phase115_rlbench_true_keypose_sweep"
OUT="${ROOT}/results/phase116_rlbench_true_keypose_gate"
PORT_BASE="${PORT_BASE:-12820}"
DISPLAY_BASE="${DISPLAY_BASE:-260}"
mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"
configs=(
  lookahead_32_r128 lookahead_48_r128 lookahead_64_r128
  lookahead_96_r128 lookahead_48_r256 lookahead_96_r256
)

for config in "${configs[@]}"; do
  while [[ ! -f "${PHASE115}/${config}/summary.json" ]]; do sleep 20; done
done

mapfile -t selected < <(
  /root/miniconda3/envs/libero/bin/python - "${PHASE115}" "${configs[@]}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
rows = []
for name in sys.argv[2:]:
    data = json.loads((root / name / "summary.json").read_text())
    rows.append((float(data["best_selection_score"]), name))
for _, name in sorted(rows)[:2]:
    print(name)
PY
)
printf '%s\n' "${selected[@]}" >"${OUT}/offline_selected_top2.txt"

tasks=(open_box open_microwave open_fridge pick_and_lift plug_charger_in_power_supply)
policy_pids=()
eval_pids=()
cleanup() {
  for pid in "${policy_pids[@]:-}"; do
    cmd="$(ps -p "${pid}" -o cmd= 2>/dev/null || true)"
    if [[ "${cmd}" == *"run_eiwam_rlbench.py"* && "${cmd}" == *"--keypose-route-max-triggers 24"* ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT

index=0
for config in "${selected[@]}"; do
  checkpoint="${PHASE115}/${config}/route_best.pt"
  for task in "${tasks[@]}"; do
    port=$((PORT_BASE + index))
    "${ROOT}/scripts/launch_phase116_true_keypose_server.sh" \
      "${checkpoint}" "${port}" "${config}" 16
    policy_pids+=("$(cat "${OUT}/${config}/policy_logs/port_${port}.pid")")
    index=$((index + 1))
  done
done

index=0
for config in "${selected[@]}"; do
  task_index=0
  for task in "${tasks[@]}"; do
    port=$((PORT_BASE + index))
    display=$((DISPLAY_BASE + index))
    seed=$((730300 + task_index))
    pid="${policy_pids[$index]}"
    shard="${OUT}/${config}/trainheldout/${task}_seed${seed}"
    mkdir -p "${shard}/videos"
    cmd="$(ps -p "${pid}" -o cmd= || true)"
    if [[ "${cmd}" != *"--port ${port}"* || "${cmd}" != *"${config}/route_best.pt"* ]]; then
      echo "refusing unverified phase116 policy pid=${pid}: ${cmd}" >&2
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
        --tasks "${task}" --variations 0 --episodes-per-variation 1 \
        --seed-base "${seed}" --max-steps 400 \
        --environment-step-timeout-seconds 60 --headless \
        --host 127.0.0.1 --port "${port}" --video-dir "${shard}/videos" \
        --results-json "${shard}/${task}.json"
    ) >"${shard}/evaluator.log" 2>&1 &
    eval_pids+=("$!")
    index=$((index + 1)); task_index=$((task_index + 1))
  done
done

runner_rc=0
for pid in "${eval_pids[@]}"; do if ! wait "${pid}"; then runner_rc=1; fi; done

/root/miniconda3/envs/libero/bin/python - "${OUT}" "${selected[@]}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]); rows = []
for config in sys.argv[2:]:
    rollouts = []
    for path in sorted((root / config / "trainheldout").glob("*_seed*/*.json")):
        rollouts.extend(json.loads(path.read_text()).get("rollouts", []))
    rows.append({
        "config": config,
        "successes": sum(bool(r.get("success")) for r in rollouts),
        "trials": len(rollouts),
        "errors": sum(bool(r.get("error")) for r in rollouts),
        "mean_steps": sum(int(r.get("steps", 400)) for r in rollouts) / len(rollouts),
    })
rows.sort(key=lambda r: (-r["successes"], r["errors"], r["mean_steps"], r["config"]))
result = {
    "schema": "sparseroute-wam.rlbench-phase116-trainheldout-gate.v1",
    "selection_split": "trainheldout",
    "validation_used": False,
    "sealed_test_used": False,
    "ranking": rows,
    "selected": rows[0]["config"] if rows and rows[0]["successes"] > 0 and rows[0]["errors"] == 0 else None,
}
(root / "trainheldout_gate_summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
PY
exit "${runner_rc}"

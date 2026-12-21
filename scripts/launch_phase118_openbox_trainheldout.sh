#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
CHECKPOINT="${ROOT}/results/phase115_rlbench_true_keypose_sweep/lookahead_32_r128/route_best.pt"
OUT="${ROOT}/results/phase118_rlbench_true_keypose_safety"
PORT_BASE="${PORT_BASE:-12860}"
DISPLAY_BASE="${DISPLAY_BASE:-300}"
mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"
variants=("scale_050 0.50" "scale_100 1.00")
policy_pids=(); eval_pids=()
cleanup() {
  for pid in "${policy_pids[@]:-}"; do
    cmd="$(ps -p "${pid}" -o cmd= 2>/dev/null || true)"
    if [[ "${cmd}" == *"run_eiwam_rlbench.py"* && "${cmd}" == *"--keypose-route-horizon 32"* ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT

index=0
for variant in "${variants[@]}"; do
  read -r tag scale <<<"${variant}"
  for offset in 0 1 2 3 4; do
    port=$((PORT_BASE + index))
    "${ROOT}/scripts/launch_phase118_true_keypose_safety_server.sh" \
      "${CHECKPOINT}" "${port}" "${scale}" "${tag}"
    policy_pids+=("$(cat "${OUT}/${tag}/policy_logs/port_${port}.pid")")
    index=$((index + 1))
  done
done

index=0
for variant in "${variants[@]}"; do
  read -r tag scale <<<"${variant}"
  for offset in 0 1 2 3 4; do
    port=$((PORT_BASE + index)); display=$((DISPLAY_BASE + index)); seed=$((730310 + offset))
    pid="${policy_pids[$index]}"; shard="${OUT}/${tag}/trainheldout/open_box_seed${seed}"
    mkdir -p "${shard}/videos"
    cmd="$(ps -p "${pid}" -o cmd= || true)"
    if [[ "${cmd}" != *"--port ${port}"* || "${cmd}" != *"--keypose-route-limit-scale ${scale}"* ]]; then
      echo "refusing unverified phase118 policy pid=${pid}: ${cmd}" >&2; exit 5
    fi
    (
      cd "${RL_ROOT}"; source env/activate_rlbench.sh
      bash env/start_xorg_headless.sh "${display}"
      export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
      "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
        --tasks open_box --variations 0 --episodes-per-variation 1 --seed-base "${seed}" \
        --max-steps 400 --environment-step-timeout-seconds 60 --headless \
        --host 127.0.0.1 --port "${port}" --video-dir "${shard}/videos" \
        --results-json "${shard}/open_box.json"
    ) >"${shard}/evaluator.log" 2>&1 &
    eval_pids+=("$!"); index=$((index + 1))
  done
done
runner_rc=0
for pid in "${eval_pids[@]}"; do if ! wait "${pid}"; then runner_rc=1; fi; done

/root/miniconda3/envs/libero/bin/python - "${OUT}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]); rows = []
for tag in ("scale_050", "scale_100"):
    rollouts = []
    for path in sorted((root / tag / "trainheldout").glob("open_box_seed*/open_box.json")):
        rollouts.extend(json.loads(path.read_text()).get("rollouts", []))
    rows.append({"variant": tag, "successes": sum(bool(r.get("success")) for r in rollouts),
                 "trials": len(rollouts), "errors": sum(bool(r.get("error")) for r in rollouts),
                 "mean_steps": sum(int(r.get("steps", 400)) for r in rollouts) / len(rollouts)})
rows.sort(key=lambda r: (-r["successes"], r["errors"], r["mean_steps"], r["variant"]))
result = {"schema": "sparseroute-wam.rlbench-phase118-trainheldout-safety.v1",
          "selection_split": "trainheldout", "validation_used": False,
          "sealed_test_used": False, "ranking": rows,
          "selected": rows[0]["variant"] if rows[0]["successes"] >= 2 and rows[0]["errors"] == 0 else None}
(root / "trainheldout_safety_summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
PY
exit "${runner_rc}"

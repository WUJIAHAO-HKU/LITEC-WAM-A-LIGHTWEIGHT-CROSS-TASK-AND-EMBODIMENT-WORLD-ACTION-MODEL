#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PHASE118="${ROOT}/results/phase118_rlbench_true_keypose_safety"
SUMMARY="${PHASE118}/trainheldout_safety_summary.json"
OUT="${ROOT}/results/phase119_rlbench_true_keypose_openbox_validation"
CHECKPOINT="${ROOT}/results/phase115_rlbench_true_keypose_sweep/lookahead_32_r128/route_best.pt"
PORT_BASE="${PORT_BASE:-12880}"
DISPLAY_BASE="${DISPLAY_BASE:-320}"
mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"
while [[ ! -f "${SUMMARY}" ]]; do sleep 20; done
selected="$(/root/miniconda3/envs/libero/bin/python -c \
  'import json,sys; print(json.load(open(sys.argv[1])).get("selected") or "none")' "${SUMMARY}")"
if [[ "${selected}" == "none" ]]; then
  echo '{"launched":false,"reason":"phase118_trainheldout_gate_failed"}' >"${OUT}/gate_status.json"
  exit 0
fi
case "${selected}" in scale_050) scale=0.50 ;; scale_100) scale=1.00 ;; *) exit 4 ;; esac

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
for offset in 0 1 2 3 4; do
  port=$((PORT_BASE + offset))
  "${ROOT}/scripts/launch_phase118_true_keypose_safety_server.sh" \
    "${CHECKPOINT}" "${port}" "${scale}" "phase119_${selected}"
  policy_pids+=("$(cat "${PHASE118}/phase119_${selected}/policy_logs/port_${port}.pid")")
done
for offset in 0 1 2 3 4; do
  port=$((PORT_BASE + offset)); display=$((DISPLAY_BASE + offset)); seed=$((740000 + offset))
  pid="${policy_pids[$offset]}"; shard="${OUT}/${selected}/open_box_seed${seed}"
  mkdir -p "${shard}/videos"
  cmd="$(ps -p "${pid}" -o cmd= || true)"
  if [[ "${cmd}" != *"--port ${port}"* || "${cmd}" != *"--keypose-route-limit-scale ${scale}"* ]]; then
    echo "refusing unverified phase119 policy pid=${pid}: ${cmd}" >&2; exit 5
  fi
  (
    cd "${RL_ROOT}"; source env/activate_rlbench.sh
    bash env/start_xorg_headless.sh "${display}"
    export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
    "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
      --tasks open_box --protocol-manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
      --split validation --episodes-per-variation 1 --seed-base "${seed}" \
      --max-steps 400 --environment-step-timeout-seconds 60 --headless \
      --host 127.0.0.1 --port "${port}" --video-dir "${shard}/videos" \
      --results-json "${shard}/open_box.json"
  ) >"${shard}/evaluator.log" 2>&1 &
  eval_pids+=("$!")
done
runner_rc=0
for pid in "${eval_pids[@]}"; do if ! wait "${pid}"; then runner_rc=1; fi; done
/root/miniconda3/envs/libero/bin/python - "${OUT}/${selected}" "${selected}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]); rollouts = []
for path in sorted(root.glob("open_box_seed*/open_box.json")):
    rollouts.extend(json.loads(path.read_text()).get("rollouts", []))
s = sum(bool(r.get("success")) for r in rollouts); e = sum(bool(r.get("error")) for r in rollouts)
result = {"schema": "sparseroute-wam.rlbench-phase119-fixed-validation.v1",
          "selected_on": "trainheldout", "variant": sys.argv[2], "split": "validation",
          "sealed_test_used": False, "successes": s, "trials": len(rollouts),
          "success_rate": s / len(rollouts) if rollouts else 0.0, "errors": e}
(root / "validation_summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
PY
exit "${runner_rc}"

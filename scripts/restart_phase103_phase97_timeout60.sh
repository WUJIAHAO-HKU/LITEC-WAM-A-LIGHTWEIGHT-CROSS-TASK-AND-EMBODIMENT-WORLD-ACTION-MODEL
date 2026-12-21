#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${1:-12756}"
DISPLAY_NUMBER="${DISPLAY_NUMBER:-167}"
OUT="${ROOT}/results/phase97_rlbench_staged_pose_then_correction/eval_open_box_validation5"
POLICY_PID_FILE="${ROOT}/results/phase97_rlbench_staged_pose_then_correction/policy_logs/port_${PORT}.pid"
OLD_EVAL_PID_FILE="${OUT}/eval.pid"
DIAG="${ROOT}/results/phase103_rlbench_eval_timeout_guard"
mkdir -p "${DIAG}" "${OUT}/videos_timeout60" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

policy_pid="$(cat "${POLICY_PID_FILE}")"
policy_cmd="$(ps -p "${policy_pid}" -o cmd= || true)"
if [[ "${policy_cmd}" != *"phase93_rlbench_correction_r8_full90/adapter_best.pt"* \
   || "${policy_cmd}" != *"--port ${PORT}"* \
   || "${policy_cmd}" != *"--correction-gate-after-contact-recovery"* ]]; then
  echo "refusing unverified Phase97 policy pid=${policy_pid}: ${policy_cmd}" >&2
  exit 3
fi

old_parent="$(cat "${OLD_EVAL_PID_FILE}" 2>/dev/null || true)"
if [[ -n "${old_parent}" ]] && kill -0 "${old_parent}" 2>/dev/null; then
  old_parent_cmd="$(ps -p "${old_parent}" -o cmd= || true)"
  if [[ "${old_parent_cmd}" != *"launch_phase97_staged_pose_then_correction_openbox_validation5.sh"* ]]; then
    echo "refusing unverified old Phase97 evaluator parent pid=${old_parent}: ${old_parent_cmd}" >&2
    exit 4
  fi
  mapfile -t children < <(pgrep -P "${old_parent}" || true)
  for child in "${children[@]}"; do
    child_cmd="$(ps -p "${child}" -o cmd= || true)"
    if [[ "${child_cmd}" != *"controlvla_eval/run_rlbench_eval.py"* ]]; then
      echo "refusing unverified evaluator child pid=${child}: ${child_cmd}" >&2
      exit 5
    fi
  done
  if ((${#children[@]})); then kill -TERM "${children[@]}"; fi
  kill -TERM "${old_parent}"
  for _ in $(seq 1 20); do
    alive=0
    kill -0 "${old_parent}" 2>/dev/null && alive=1
    for child in "${children[@]}"; do kill -0 "${child}" 2>/dev/null && alive=1; done
    ((alive == 0)) && break
    sleep 0.25
  done
  for child in "${children[@]}"; do
    if kill -0 "${child}" 2>/dev/null; then kill -KILL "${child}"; fi
  done
  if kill -0 "${old_parent}" 2>/dev/null; then kill -KILL "${old_parent}"; fi
fi

if [[ -f "${OUT}/open_box.json" ]]; then
  mv "${OUT}/open_box.json" "${DIAG}/pre_timeout_open_box.json"
fi
cp "${OUT}/eval.log" "${DIAG}/pre_timeout_eval.log"

(
  cd "${RL_ROOT}"
  # shellcheck disable=SC1091
  source env/activate_rlbench.sh
  bash env/start_xorg_headless.sh "${DISPLAY_NUMBER}"
  export DISPLAY=":${DISPLAY_NUMBER}"
  export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
  "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
    --tasks open_box \
    --protocol-manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
    --split validation --episodes-per-variation 5 --seed-base 740000 \
    --max-steps 400 --environment-step-timeout-seconds 60 \
    --headless --host 127.0.0.1 --port "${PORT}" \
    --video-dir "${OUT}/videos_timeout60" --results-json "${OUT}/open_box.json"
) >"${OUT}/eval_timeout60.log" 2>&1 < /dev/null &
new_eval_pid="$!"
echo "${new_eval_pid}" >"${OLD_EVAL_PID_FILE}"

printf '[phase103] retained_policy_pid=%s new_eval_parent_pid=%s port=%s timeout_seconds=60\n' \
  "${policy_pid}" "${new_eval_pid}" "${PORT}"

#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${1:-12756}"
DISPLAY_NUMBER="${DISPLAY_NUMBER:-168}"
OUT="${ROOT}/results/phase98_rlbench_multitask_gated/eval_validation_seed740000"
POLICY_OUT="${ROOT}/results/phase98_rlbench_multitask_gated/policy_logs"
CHECKPOINT="${ROOT}/results/phase94_rlbench_multitask_correction_r8/adapter_best.pt"
TASKS=(close_box open_box pick_and_lift slide_cabinet_open toilet_seat_up)
mkdir -p "${OUT}/videos_timeout60" "${POLICY_OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"

nohup /root/miniconda3/envs/libero/bin/python scripts/run_eiwam_rlbench.py \
  --adapter-checkpoint "${CHECKPOINT}" \
  --rlbench-root "${RL_ROOT}" --host 127.0.0.1 --port "${PORT}" \
  --anchor-weight 1.0 --chunk-exec-steps 4 \
  --position-only-tasks reach_target \
  --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
  --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
  --correction-gate-tasks "${TASKS[@]}" \
  --correction-gate-window 12 --correction-gate-threshold 0.008 \
  --correction-gate-min-step 40 --correction-gate-horizon 32 \
  --correction-gate-cooldown 20 --correction-gate-scale 1.0 \
  >"${POLICY_OUT}/port_${PORT}.log" 2>&1 < /dev/null &
POLICY_PID="$!"
echo "${POLICY_PID}" >"${POLICY_OUT}/port_${PORT}.pid"
for _ in $(seq 1 30); do
  if grep -q "serving official 8-D actions" "${POLICY_OUT}/port_${PORT}.log"; then break; fi
  if ! kill -0 "${POLICY_PID}" 2>/dev/null; then
    cat "${POLICY_OUT}/port_${PORT}.log" >&2
    exit 3
  fi
  sleep 1
done
grep -q "serving official 8-D actions" "${POLICY_OUT}/port_${PORT}.log"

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
    --split validation --episodes-per-variation 1 --seed-base 740000 \
    --max-steps 400 --environment-step-timeout-seconds 60 \
    --headless --host 127.0.0.1 --port "${PORT}" \
    --video-dir "${OUT}/videos_timeout60" --results-json "${OUT}/results.json"
) >"${OUT}/eval_timeout60.log" 2>&1 < /dev/null &
EVAL_PID="$!"
echo "${EVAL_PID}" >"${OUT}/eval.pid"
printf '[phase98] policy_pid=%s eval_pid=%s port=%s tasks=%s\n' \
  "${POLICY_PID}" "${EVAL_PID}" "${PORT}" "${TASKS[*]}"

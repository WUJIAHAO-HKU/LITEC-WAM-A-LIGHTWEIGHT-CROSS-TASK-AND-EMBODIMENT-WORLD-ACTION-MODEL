#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${1:-12756}"
DISPLAY_NUMBER="${DISPLAY_NUMBER:-167}"
OUT="${ROOT}/results/phase97_rlbench_staged_pose_then_correction/eval_open_box_validation5"
POLICY_OUT="${ROOT}/results/phase97_rlbench_staged_pose_then_correction/policy_logs"
CHECKPOINT="${ROOT}/results/phase93_rlbench_correction_r8_full90/adapter_best.pt"
mkdir -p "${OUT}/videos" "${POLICY_OUT}" "${RL_ROOT}/cache/xdg-runtime"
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
  --contact-recovery-calibration results/phase85_rlbench_pose_contact_recovery/contact_recovery_pose_train.json \
  --contact-recovery-tasks open_box \
  --contact-recovery-window 12 --contact-recovery-threshold 0.008 \
  --contact-recovery-min-step 40 --contact-recovery-horizon 32 \
  --contact-recovery-cooldown 20 --contact-recovery-weight 1.0 \
  --contact-recovery-max-distance 0.08 --contact-recovery-max-step 0.04 \
  --contact-recovery-neighbors 8 --contact-recovery-orientation-weight 0.04 \
  --contact-recovery-use-expert-gripper \
  --correction-gate-tasks open_box --correction-gate-after-contact-recovery \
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
    --tasks open_box \
    --protocol-manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
    --split validation --episodes-per-variation 5 --seed-base 740000 \
    --max-steps 400 --headless --host 127.0.0.1 --port "${PORT}" \
    --video-dir "${OUT}/videos" --results-json "${OUT}/open_box.json"
) >"${OUT}/eval.log" 2>&1 < /dev/null &
EVAL_PID="$!"
echo "${EVAL_PID}" >"${OUT}/eval.pid"
printf '[phase97] policy_pid=%s eval_pid=%s port=%s\n' \
  "${POLICY_PID}" "${EVAL_PID}" "${PORT}"

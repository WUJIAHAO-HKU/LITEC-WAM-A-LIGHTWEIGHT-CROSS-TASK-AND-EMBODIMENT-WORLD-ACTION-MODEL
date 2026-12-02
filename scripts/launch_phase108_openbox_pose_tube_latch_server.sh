#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${1:-12759}"
OUT="${ROOT}/results/phase108_rlbench_openbox_pose_tube_latch/policy_logs"
mkdir -p "${OUT}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"

nohup /root/miniconda3/envs/libero/bin/python -u scripts/run_eiwam_rlbench.py \
  --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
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
  --gripper-latch-tasks open_box \
  >"${OUT}/port_${PORT}.log" 2>&1 < /dev/null &
PID="$!"
echo "${PID}" >"${OUT}/port_${PORT}.pid"

for _ in $(seq 1 60); do
  if grep -q "serving official 8-D actions" "${OUT}/port_${PORT}.log"; then
    printf '[phase108-policy] ready pid=%s port=%s\n' "${PID}" "${PORT}"
    exit 0
  fi
  if ! kill -0 "${PID}" 2>/dev/null; then
    cat "${OUT}/port_${PORT}.log" >&2
    exit 3
  fi
  sleep 1
done
echo "phase108 policy readiness timeout" >&2
exit 4

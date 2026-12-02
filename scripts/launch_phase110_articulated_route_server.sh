#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${1:?port is required}"
OUT="${ROOT}/results/phase110_rlbench_articulated_sparse_route/policy_logs"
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
  --contact-recovery-tasks open_box open_fridge open_microwave toilet_seat_up slide_cabinet_open close_box toilet_seat_down \
  --contact-recovery-window 12 --contact-recovery-threshold 0.008 \
  --contact-recovery-min-step 40 --contact-recovery-horizon 32 \
  --contact-recovery-cooldown 20 --contact-recovery-weight 1.0 \
  --contact-recovery-max-distance 0.08 --contact-recovery-max-step 0.04 \
  --contact-recovery-neighbors 8 --contact-recovery-orientation-weight 0.04 \
  --contact-recovery-use-expert-gripper \
  --gripper-latch-tasks open_box open_fridge open_microwave toilet_seat_up slide_cabinet_open \
  >"${OUT}/port_${PORT}.log" 2>&1 < /dev/null &
pid="$!"
echo "${pid}" >"${OUT}/port_${PORT}.pid"

for _ in $(seq 1 60); do
  if grep -q "serving official 8-D actions" "${OUT}/port_${PORT}.log"; then
    printf '[phase110-policy] ready pid=%s port=%s\n' "${pid}" "${PORT}"
    exit 0
  fi
  if ! kill -0 "${pid}" 2>/dev/null; then
    cat "${OUT}/port_${PORT}.log" >&2
    exit 3
  fi
  sleep 1
done
echo "phase110 policy readiness timeout" >&2
exit 4

#!/usr/bin/env bash
set -euo pipefail

PAPER_ROOT="${PAPER_ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RLBENCH_ROOT="${RLBENCH_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
CHECKPOINT="${PAPER_ROOT}/results/phase82_rlbench_query_spatial_full10k/adapter_best.pt"
CALIBRATION="${PAPER_ROOT}/results/phase84_rlbench_contact_recovery/contact_recovery_train.json"
OUTPUT_ROOT="${PAPER_ROOT}/results/phase84_rlbench_contact_recovery/policy_logs"
mkdir -p "${OUTPUT_ROOT}"

launch_server() {
  local port="$1"
  shift
  cd "${PAPER_ROOT}"
  export PYTHONPATH="${PAPER_ROOT}/src:${PAPER_ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
  nohup /root/miniconda3/envs/libero/bin/python scripts/run_eiwam_rlbench.py \
      --adapter-checkpoint "${CHECKPOINT}" \
      --rlbench-root "${RLBENCH_ROOT}" \
      --host 127.0.0.1 \
      --port "${port}" \
      --anchor-weight 1.0 \
      --chunk-exec-steps 4 \
      --position-only-tasks reach_target \
      --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
      --reach-target-servo-weight 1.0 \
      --reach-target-max-step 0.04 \
      --contact-recovery-calibration "${CALIBRATION}" \
      --contact-recovery-tasks "$@" \
      --contact-recovery-window 12 \
      --contact-recovery-threshold 0.008 \
      --contact-recovery-min-step 40 \
      --contact-recovery-horizon 4 \
      --contact-recovery-cooldown 20 \
      --contact-recovery-weight 1.0 \
      --contact-recovery-max-distance 0.08 \
      --contact-recovery-max-step 0.04 \
      --contact-recovery-neighbors 8 \
      >"${OUTPUT_ROOT}/port_${port}.log" 2>&1 < /dev/null &
}

PIDS=()
launch_server 12745 close_box open_box; PIDS+=("$!")
launch_server 12746 open_microwave slide_cabinet_open; PIDS+=("$!")
launch_server 12747 toilet_seat_up open_fridge; PIDS+=("$!")
printf '%s\n' "${PIDS[@]}" >"${OUTPUT_ROOT}/server.pids"
echo "[phase84-contact] servers: ${PIDS[*]}"

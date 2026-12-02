#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
CHECKPOINT="${1:?true-keypose checkpoint is required}"
PORT="${2:?port is required}"
TAG="${3:?tag is required}"
HORIZON="${4:-16}"
OUT="${ROOT}/results/phase116_rlbench_true_keypose_gate/${TAG}/policy_logs"
mkdir -p "${OUT}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
tasks=(
  close_box plug_charger_in_power_supply toilet_seat_down
  put_umbrella_in_umbrella_stand slide_cabinet_open pick_and_lift
  open_box open_microwave unplug_charger toilet_seat_up open_fridge
)

nohup /root/miniconda3/envs/libero/bin/python -u scripts/run_eiwam_rlbench.py \
  --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
  --rlbench-root "${RL_ROOT}" --host 127.0.0.1 --port "${PORT}" \
  --anchor-weight 1.0 --chunk-exec-steps "${HORIZON}" \
  --position-only-tasks reach_target \
  --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
  --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
  --keypose-route-checkpoint "${CHECKPOINT}" \
  --keypose-route-tasks "${tasks[@]}" \
  --keypose-route-window 2 --keypose-route-threshold 1.0 \
  --keypose-route-min-step 2 --keypose-route-horizon "${HORIZON}" \
  --keypose-route-cooldown 0 --keypose-route-max-triggers 24 \
  --keypose-route-limit-scale 1.0 \
  >"${OUT}/port_${PORT}.log" 2>&1 < /dev/null &
pid="$!"
echo "${pid}" >"${OUT}/port_${PORT}.pid"
for _ in $(seq 1 90); do
  if grep -q "serving official 8-D actions" "${OUT}/port_${PORT}.log"; then
    printf '[phase116-policy] ready pid=%s port=%s tag=%s horizon=%s\n' \
      "${pid}" "${PORT}" "${TAG}" "${HORIZON}"
    exit 0
  fi
  if ! kill -0 "${pid}" 2>/dev/null; then
    cat "${OUT}/port_${PORT}.log" >&2
    exit 3
  fi
  sleep 1
done
echo "phase116 policy readiness timeout" >&2
exit 4

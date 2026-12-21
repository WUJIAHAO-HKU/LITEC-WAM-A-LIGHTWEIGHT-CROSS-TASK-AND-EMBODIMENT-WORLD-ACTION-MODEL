#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
CHECKPOINT="${1:?keypose checkpoint is required}"
PORT="${2:?port is required}"
LIMIT_SCALE="${3:?limit scale is required}"
COOLDOWN="${4:?cooldown is required}"
MAX_TRIGGERS="${5:?max triggers is required}"
TAG="${6:?tag is required}"
OUT="${ROOT}/results/phase113_rlbench_safety_keypose_sweep/${TAG}/policy_logs"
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
  --anchor-weight 1.0 --chunk-exec-steps 4 \
  --position-only-tasks reach_target \
  --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
  --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
  --keypose-route-checkpoint "${CHECKPOINT}" \
  --keypose-route-tasks "${tasks[@]}" \
  --keypose-route-window 12 --keypose-route-threshold 0.008 \
  --keypose-route-min-step 40 --keypose-route-horizon 4 \
  --keypose-route-cooldown "${COOLDOWN}" \
  --keypose-route-max-triggers "${MAX_TRIGGERS}" \
  --keypose-route-limit-scale "${LIMIT_SCALE}" \
  >"${OUT}/port_${PORT}.log" 2>&1 < /dev/null &
pid="$!"
echo "${pid}" >"${OUT}/port_${PORT}.pid"

for _ in $(seq 1 90); do
  if grep -q "serving official 8-D actions" "${OUT}/port_${PORT}.log"; then
    printf '[phase113-policy] ready pid=%s port=%s tag=%s scale=%s cooldown=%s max_triggers=%s\n' \
      "${pid}" "${PORT}" "${TAG}" "${LIMIT_SCALE}" "${COOLDOWN}" "${MAX_TRIGGERS}"
    exit 0
  fi
  if ! kill -0 "${pid}" 2>/dev/null; then
    cat "${OUT}/port_${PORT}.log" >&2
    exit 3
  fi
  sleep 1
done
echo "phase113 policy readiness timeout" >&2
exit 4

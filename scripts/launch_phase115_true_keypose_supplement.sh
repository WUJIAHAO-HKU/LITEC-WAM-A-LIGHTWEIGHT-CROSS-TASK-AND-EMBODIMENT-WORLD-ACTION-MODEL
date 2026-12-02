#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
PYTHON=/root/miniconda3/envs/libero/bin/python
OUT="${ROOT}/results/phase115_rlbench_true_keypose_sweep"
mkdir -p "${OUT}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"

tasks=(
  close_box plug_charger_in_power_supply toilet_seat_down
  put_umbrella_in_umbrella_stand slide_cabinet_open pick_and_lift
  open_box open_microwave unplug_charger toilet_seat_up open_fridge
)
configs=("32 128" "64 128" "48 256" "96 256")
pids=()
for config in "${configs[@]}"; do
  read -r lookahead rank <<<"${config}"
  run="${OUT}/lookahead_${lookahead}_r${rank}"
  mkdir -p "${run}"
  nohup "${PYTHON}" -u scripts/train_phase115_rlbench_true_keypose_route.py \
    --manifest manifests/rlbench_eiwam_mt15_phase82_full_query_spatial.json \
    --base-checkpoint results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt \
    --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
    --feature-cache-root data/rlbench_mt15_feature_cache \
    --spatial-cache-root data/rlbench_mt15_spatial_cache_g16 \
    --output-dir "${run}" --tasks "${tasks[@]}" \
    --lookahead-frames "${lookahead}" --rank "${rank}" --steps 4000 \
    --batch-size 128 --workers 8 --learning-rate 2e-4 \
    --weight-decay 1e-4 --eval-every 200 --seed "$((20261100 + lookahead + rank))" \
    >"${run}/train.log" 2>&1 < /dev/null &
  pid="$!"
  echo "${pid}" >"${run}/train.pid"
  pids+=("${pid}")
done
printf '[phase115-supplement] launched: %s\n' "${pids[*]}"
runner_rc=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then runner_rc=1; fi
done
exit "${runner_rc}"

#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
OUT="${ROOT}/results/phase111_rlbench_keypose_capacity_sweep"
mkdir -p "${OUT}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"

tasks=(
  close_box plug_charger_in_power_supply toilet_seat_down
  put_umbrella_in_umbrella_stand slide_cabinet_open pick_and_lift
  open_box open_microwave unplug_charger toilet_seat_up open_fridge
)
configs=(l12_r128 l24_r128 l48_r128 l24_r256)
lookaheads=(12 24 48 24)
ranks=(128 128 128 256)

for i in 0 1 2 3; do
  name="${configs[$i]}"
  run="${OUT}/${name}"
  mkdir -p "${run}"
  nohup /root/miniconda3/envs/libero/bin/python -u \
    scripts/train_phase105_rlbench_keypose_route.py \
    --manifest manifests/rlbench_eiwam_mt15_phase82_full_query_spatial.json \
    --base-checkpoint results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt \
    --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
    --feature-cache-root data/rlbench_mt15_feature_cache \
    --spatial-cache-root data/rlbench_mt15_spatial_cache_g16 \
    --output-dir "${run}" --tasks "${tasks[@]}" \
    --lookahead-frames "${lookaheads[$i]}" --rank "${ranks[$i]}" \
    --steps 4000 --batch-size 128 --workers 4 \
    --learning-rate 2e-4 --weight-decay 1e-4 --eval-every 200 \
    --seed "$((20260911 + i))" \
    >"${run}/train.log" 2>&1 < /dev/null &
  echo "$!" >"${run}/train.pid"
  printf '[phase111] %s pid=%s lookahead=%s rank=%s\n' \
    "${name}" "$!" "${lookaheads[$i]}" "${ranks[$i]}"
done

#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
P125="${ROOT}/results/phase125_rlbench_rgbd_pilot/summary.json"
POINT_CACHE="${ROOT}/results/phase125_rlbench_point_cache/summary.json"
OUT="${ROOT}/results/phase126_rlbench_point_route_sweep"
while [[ ! -f "${P125}" ]]; do sleep 20; done
while [[ ! -f "${POINT_CACHE}" ]]; do sleep 20; done
mkdir -p "${OUT}"; cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
tasks=(open_box open_microwave open_fridge pick_and_lift plug_charger_in_power_supply toilet_seat_up)
pids=()
for spec in "128:20261828" "256:20261956"; do
  rank="${spec%%:*}"; seed="${spec##*:}"; dir="${OUT}/point_r${rank}"
  mkdir -p "${dir}"
  /root/miniconda3/envs/libero/bin/python -u scripts/train_phase126_rlbench_point_route.py \
    --manifest manifests/rlbench_eiwam_mt15_v1.json \
    --data-root data/rlbench_mt15_rgbd_pilot \
    --point-cache-root data/rlbench_mt15_point_cache_g16 \
    --base-checkpoint results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt \
    --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
    --output-dir "${dir}" --tasks "${tasks[@]}" \
    --train-episodes 16 --total-episodes 20 --horizon 4 --grid-size 16 \
    --rank "${rank}" --point-width 64 --queries 8 --steps 8000 \
    --batch-size 128 --workers 8 --eval-every 200 --learning-rate 2e-4 --seed "${seed}" \
    >"${dir}/train.log" 2>&1 &
  pids+=("$!")
done
rc=0; for pid in "${pids[@]}"; do if ! wait "${pid}"; then rc=1; fi; done
exit "${rc}"

#!/usr/bin/env bash
set -euo pipefail
ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
while [[ ! -f "${ROOT}/results/phase129_rlbench_point_cache_full90/summary.json" ]]; do sleep 30; done
OUT="${ROOT}/results/phase130_rlbench_point_route_full90_sweep"; mkdir -p "${OUT}"; cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
tasks=(open_box open_microwave open_fridge pick_and_lift plug_charger_in_power_supply toilet_seat_up); pids=()
for spec in "128:20263028:0.1:point_r128" "256:20263156:0.1:point_r256" "256:20263156:0:point_r256_posefrozen" "256:20263156:1.0:point_r256_warmfull"; do
  IFS=: read -r rank seed pose_scale name <<<"${spec}"
  dir="${OUT}/${name}"; mkdir -p "${dir}"
  /root/miniconda3/envs/libero/bin/python -u scripts/train_phase126_rlbench_point_route.py \
    --manifest manifests/rlbench_eiwam_mt15_v1.json --data-root data/rlbench_mt15_rgbd_pilot \
    --point-cache-root data/rlbench_mt15_point_cache_g16 \
    --base-checkpoint results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt \
    --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
    --output-dir "${dir}" --tasks "${tasks[@]}" --train-episodes 80 --total-episodes 90 \
    --horizon 4 --grid-size 16 --rank "${rank}" --point-width 64 --queries 8 \
    --steps 12000 --batch-size 256 --workers 8 --eval-every 300 --learning-rate 2e-4 \
    --gripper-transition-weight 20 \
    --init-route-checkpoint "results/phase126_rlbench_point_route_sweep/point_r${rank}/route_best.pt" \
    --warm-pose-gradient-scale "${pose_scale}" \
    --seed "${seed}" \
    >"${dir}/train.log" 2>&1 & pids+=("$!")
done
rc=0; for pid in "${pids[@]}"; do if ! wait "${pid}"; then rc=1; fi; done; exit "${rc}"

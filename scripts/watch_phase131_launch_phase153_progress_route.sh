#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
OUT="${ROOT}/results/phase153_rlbench_progress_point_route_full90"

mkdir -p "${OUT}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
tasks=(open_box open_microwave open_fridge pick_and_lift plug_charger_in_power_supply toilet_seat_up)
for task in "${tasks[@]}"; do
  count="$(find data/rlbench_mt15_rgbd_pilot/"${task}" -type f -name 'episode*.npz' 2>/dev/null | wc -l)"
  [[ "${count}" -ge 90 ]] || { echo "${task} has only ${count}/90 frozen train episodes" >&2; exit 9; }
done
pids=()
for spec in "4:20265304:progress_h4_r256" "8:20265308:progress_h8_r256"; do
  IFS=: read -r horizon seed name <<<"${spec}"
  dir="${OUT}/${name}"; mkdir -p "${dir}"
  /root/miniconda3/envs/libero/bin/python -u scripts/train_phase126_rlbench_point_route.py \
    --manifest manifests/rlbench_eiwam_mt15_v1.json \
    --data-root data/rlbench_mt15_rgbd_pilot \
    --point-cache-root data/rlbench_mt15_point_cache_g16 \
    --base-checkpoint results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt \
    --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
    --output-dir "${dir}" --tasks "${tasks[@]}" \
    --train-episodes 80 --total-episodes 90 --horizon "${horizon}" \
    --grid-size 16 --rank 256 --point-width 64 --queries 8 \
    --steps 16000 --batch-size 256 --workers 6 --eval-every 400 \
    --learning-rate 2e-4 --gripper-transition-weight 20 \
    --progress-condition --seed "${seed}" >"${dir}/train.log" 2>&1 &
  pids+=("$!"); echo "$!" >"${dir}/train.pid"
done
rc=0
for pid in "${pids[@]}"; do if ! wait "${pid}"; then rc=1; fi; done
exit "${rc}"

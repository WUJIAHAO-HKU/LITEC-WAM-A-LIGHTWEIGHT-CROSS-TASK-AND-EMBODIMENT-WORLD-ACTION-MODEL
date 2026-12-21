#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
P153="${ROOT}/results/phase153_rlbench_progress_point_route_full90"
P158="${ROOT}/results/phase158_rlbench_progress_motion_balanced_full90"
P154="${ROOT}/results/phase154_rlbench_progress_point_route_gate"
P146="${ROOT}/results/phase146_rlbench_point_cache_route11_full90"
OUT="${ROOT}/results/phase147_rlbench_point_route11_full90_sweep"

while [[ ! -s "${P146}/summary.json" || ! -s "${P154}/summary.json" \
        || ! -s "${P153}/progress_h4_r256/route_best.pt" \
        || ! -s "${P153}/progress_h8_r256/route_best.pt" \
        || ! -s "${P158}/motion_h4_r256/route_best.pt" \
        || ! -s "${P158}/motion_h8_r256/route_best.pt" ]]; do
  sleep 30
done
rank=256
selected_progress="$(tr -d '[:space:]' <"${P154}/selected_progress.txt")"
case "${selected_progress}" in
  motion_*) initial_root="${P158}"; initial_prefix=motion; sampling_args=(--motion-balanced-sampling --motion-sampling-boost 3 --transition-sampling-boost 6) ;;
  progress_*) initial_root="${P153}"; initial_prefix=progress; sampling_args=() ;;
  *) echo "unexpected Phase154 progress selection: ${selected_progress}" >&2; exit 7 ;;
esac

mkdir -p "${OUT}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
tasks=(close_box plug_charger_in_power_supply toilet_seat_down put_umbrella_in_umbrella_stand slide_cabinet_open pick_and_lift open_box open_microwave unplug_charger toilet_seat_up open_fridge)
pids=()

launch_one() {
  local name="$1" horizon="$2" pose_scale="$3" seed="$4"
  local output="${OUT}/${name}" initial
  if [[ "${horizon}" -eq 4 ]]; then
    initial="${initial_root}/${initial_prefix}_h4_r256/route_best.pt"
  else
    initial="${initial_root}/${initial_prefix}_h8_r256/route_best.pt"
  fi
  mkdir -p "${output}"
  /root/miniconda3/envs/libero/bin/python -u scripts/train_phase126_rlbench_point_route.py \
    --manifest manifests/rlbench_eiwam_mt15_v1.json \
    --data-root data/rlbench_mt15_rgbd_pilot \
    --point-cache-root data/rlbench_mt15_point_cache_g16 \
    --base-checkpoint results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt \
    --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
    --output-dir "${output}" --tasks "${tasks[@]}" \
    --train-episodes 80 --total-episodes 90 --horizon "${horizon}" \
    --grid-size 16 --rank "${rank}" --point-width 64 --queries 8 \
    --steps 18000 --batch-size 256 --workers 8 --eval-every 300 \
    --learning-rate 2e-4 --gripper-transition-weight 20 \
    --init-route-checkpoint "${initial}" --allow-new-task-rows \
    --progress-condition \
    "${sampling_args[@]}" \
    --warm-pose-gradient-scale "${pose_scale}" --seed "${seed}" \
    >"${output}/train.log" 2>&1 &
  pids+=("$!")
  echo "$!" >"${output}/train.pid"
}

launch_one h4_warm010 4 0.1 20264701
launch_one h4_warm100 4 1.0 20264702
launch_one h8_warm010 8 0.1 20264703
launch_one h8_warm100 8 1.0 20264704

rc=0
for pid in "${pids[@]}"; do if ! wait "${pid}"; then rc=1; fi; done
for name in h4_warm010 h4_warm100 h8_warm010 h8_warm100; do
  [[ -s "${OUT}/${name}/summary.json" ]] || rc=1
done
exit "${rc}"

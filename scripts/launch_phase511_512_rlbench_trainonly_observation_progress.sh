#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST="$ROOT/manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
DATA="$ROOT/data/rlbench_mt15_rgbd_pilot"
POINTS="$ROOT/data/rlbench_mt15_point_cache_g16"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
ADAPTER="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
ROUTE_ROOT="$ROOT/results/phase511_rlbench_trainonly_weak5_point_route"
PROGRESS_ROOT="$ROOT/results/phase512_rlbench_trainonly_weak5_observation_progress"
TASKS=(
  plug_charger_in_power_supply
  put_umbrella_in_umbrella_stand
  slide_cabinet_open
  open_microwave
  open_fridge
)

mkdir -p "$ROUTE_ROOT" "$PROGRESS_ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"

run_seed() {
  local seed="$1"
  local route_out="$ROUTE_ROOT/seed_$seed"
  local progress_out="$PROGRESS_ROOT/seed_$seed"
  mkdir -p "$route_out" "$progress_out"
  if [[ ! -s "$route_out/summary.json" || ! -s "$route_out/route_best.pt" ]]; then
    "$PYTHON" -u "$ROOT/scripts/train_phase126_rlbench_point_route.py" \
      --manifest "$MANIFEST" --data-root "$DATA" --point-cache-root "$POINTS" \
      --base-checkpoint "$BASE" --adapter-checkpoint "$ADAPTER" \
      --output-dir "$route_out" --tasks "${TASKS[@]}" \
      --train-episodes 64 --total-episodes 72 --horizon 4 --grid-size 16 \
      --rank 256 --point-width 64 --queries 8 --steps 6000 --batch-size 128 \
      --workers 4 --eval-every 200 --learning-rate 2e-4 \
      --gripper-transition-weight 20 --motion-balanced-sampling \
      --motion-sampling-boost 3 --transition-sampling-boost 6 \
      --progress-condition --seed "$seed" > "$route_out/train.log" 2>&1
  fi
  if [[ ! -s "$progress_out/summary.json" || ! -s "$progress_out/route_best.pt" ]]; then
    "$PYTHON" -u "$ROOT/scripts/train_phase159_rlbench_observation_progress.py" \
      --manifest "$MANIFEST" --data-root "$DATA" --point-cache-root "$POINTS" \
      --base-route-checkpoint "$route_out/route_best.pt" \
      --output-dir "$progress_out" --train-episodes 64 --total-episodes 72 \
      --rank 128 --point-width 64 --queries 8 --steps 6000 --batch-size 256 \
      --workers 4 --eval-every 200 --learning-rate 3e-4 \
      --seed "$seed" > "$progress_out/train.log" 2>&1
  fi
}

pids=()
for seed in 20260908 20260909 20260910; do
  run_seed "$seed" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"

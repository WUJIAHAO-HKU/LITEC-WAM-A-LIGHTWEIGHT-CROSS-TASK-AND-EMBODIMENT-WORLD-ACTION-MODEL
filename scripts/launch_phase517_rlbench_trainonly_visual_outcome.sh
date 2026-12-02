#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST="$ROOT/manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
DATA="$ROOT/data/rlbench_mt15_rgbd_pilot"
POINTS="$ROOT/data/rlbench_mt15_point_cache_g16"
ADAPTER="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
OUT="$ROOT/results/phase517_rlbench_trainonly_visual_outcome"
TASKS=(
  plug_charger_in_power_supply
  put_umbrella_in_umbrella_stand
  slide_cabinet_open
  open_microwave
  open_fridge
)

mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"

run_seed() {
  local seed="$1"
  local seed_out="$OUT/seed_$seed"
  mkdir -p "$seed_out"
  "$PYTHON" -u "$ROOT/scripts/train_phase517_rlbench_visual_outcome.py" \
    --manifest "$MANIFEST" \
    --data-root "$DATA" \
    --point-cache-root "$POINTS" \
    --adapter-checkpoint "$ADAPTER" \
    --output-dir "$seed_out" \
    --tasks "${TASKS[@]}" \
    --train-episodes 64 \
    --total-episodes 72 \
    --grid-size 16 \
    --rank 128 \
    --point-width 64 \
    --queries 8 \
    --steps 3000 \
    --batch-size 256 \
    --workers 4 \
    --eval-every 100 \
    --learning-rate 3e-4 \
    --negative-end 0.75 \
    --positive-start 0.90 \
    --seed "$seed" > "$seed_out/train.log" 2>&1
}

pids=()
for seed in 20260911 20260912 20260913; do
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


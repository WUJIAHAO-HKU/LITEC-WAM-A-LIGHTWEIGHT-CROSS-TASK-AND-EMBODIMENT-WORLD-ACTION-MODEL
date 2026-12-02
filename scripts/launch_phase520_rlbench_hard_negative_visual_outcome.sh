#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST="$ROOT/manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
DATA="$ROOT/data/rlbench_mt15_rgbd_pilot"
POINTS="$ROOT/data/rlbench_mt15_point_cache_g16"
ADAPTER="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
INITIAL="$ROOT/results/phase517_rlbench_trainonly_visual_outcome/seed_20260911/outcome_best.pt"
HARD_ROOT="$ROOT/results/phase519_rlbench_visual_outcome_hard_negatives/terminal_features"
RESULT_ROOT="$ROOT/results/phase519_rlbench_visual_outcome_hard_negatives"
OUT="${PHASE520_OUT:-$ROOT/results/phase520_rlbench_hard_negative_visual_outcome}"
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
  "$PYTHON" -u "$ROOT/scripts/train_phase520_rlbench_hard_negative_visual_outcome.py" \
    --manifest "$MANIFEST" \
    --data-root "$DATA" \
    --point-cache-root "$POINTS" \
    --hard-negative-root "$HARD_ROOT" \
    --hard-negative-result-root "$RESULT_ROOT" \
    --adapter-checkpoint "$ADAPTER" \
    --initial-outcome-checkpoint "$INITIAL" \
    --output-dir "$seed_out" \
    --tasks "${TASKS[@]}" \
    --train-negative-seeds 730072 730073 730074 \
    --selection-negative-seeds 730075 \
    --demo-train-episodes 64 \
    --demo-total-episodes 72 \
    --positive-start 0.90 \
    --grid-size 16 \
    --steps 1200 \
    --batch-size 256 \
    --workers 4 \
    --eval-every 50 \
    --learning-rate 1e-4 \
    --seed "$seed" > "$seed_out/train.log" 2>&1
}

pids=()
for seed in 20260914 20260915 20260916; do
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

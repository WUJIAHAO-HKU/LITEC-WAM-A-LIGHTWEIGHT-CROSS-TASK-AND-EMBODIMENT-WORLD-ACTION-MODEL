#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST="$ROOT/manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
DATA="$ROOT/data/rlbench_mt15_rgbd_pilot"
POINTS="$ROOT/data/rlbench_mt15_point_cache_g16"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
ADAPTER="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
OUT="$ROOT/results/phase649_rlbench_put_point_route"

mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"

run_seed() {
  local seed="$1"
  local seed_out="$OUT/seed_$seed"
  mkdir -p "$seed_out"
  if [[ ! -s "$seed_out/summary.json" || ! -s "$seed_out/route_best.pt" ]]; then
    "$PYTHON" -u "$ROOT/scripts/train_phase126_rlbench_point_route.py" \
      --manifest "$MANIFEST" --data-root "$DATA" --point-cache-root "$POINTS" \
      --base-checkpoint "$BASE" --adapter-checkpoint "$ADAPTER" \
      --output-dir "$seed_out" --tasks put_umbrella_in_umbrella_stand \
      --train-episodes 64 --total-episodes 72 --horizon 4 --grid-size 16 \
      --rank 256 --point-width 64 --queries 8 --steps 6000 --batch-size 128 \
      --workers 4 --eval-every 200 --learning-rate 2e-4 \
      --gripper-transition-weight 20 --motion-balanced-sampling \
      --motion-sampling-boost 3 --transition-sampling-boost 6 \
      --progress-condition --seed "$seed" > "$seed_out/train.log" 2>&1
  fi
}

pids=()
for seed in 20260920 20260921 20260922; do
  run_seed "$seed" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
"$PYTHON" "$ROOT/scripts/select_phase649_rlbench_put_point_route.py"
exit "$status"

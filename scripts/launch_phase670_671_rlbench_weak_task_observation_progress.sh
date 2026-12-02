#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST="$ROOT/manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
DATA="$ROOT/data/rlbench_mt15_rgbd_pilot"
POINTS="$ROOT/data/rlbench_mt15_point_cache_g16"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"

run_one() {
  local source="$1"
  local output="$2"
  local seed="$3"
  local route="$ROOT/results/$source/seed_$seed/route_best.pt"
  local progress_out="$ROOT/results/$output/seed_$seed/progress"
  mkdir -p "$progress_out"
  if [[ ! -s "$progress_out/summary.json" || ! -s "$progress_out/route_best.pt" ]]; then
    "$PYTHON" -u "$ROOT/scripts/train_phase159_rlbench_observation_progress.py" \
      --manifest "$MANIFEST" --data-root "$DATA" --point-cache-root "$POINTS" \
      --base-route-checkpoint "$route" --output-dir "$progress_out" \
      --train-episodes 64 --total-episodes 72 --rank 128 --point-width 64 \
      --queries 8 --steps 6000 --batch-size 256 --workers 4 \
      --eval-every 200 --learning-rate 3e-4 --seed "$seed" \
      > "$progress_out/train.log" 2>&1
  fi
}

pids=()
for seed in 20260917 20260918 20260919; do
  run_one phase645_rlbench_plug_point_route phase670_rlbench_plug_observation_progress "$seed" &
  pids+=("$!")
done
for seed in 20260920 20260921 20260922; do
  run_one phase649_rlbench_put_point_route phase671_rlbench_put_observation_progress "$seed" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
"$PYTHON" "$ROOT/scripts/select_phase670_671_rlbench_observation_progress.py"
exit "$status"

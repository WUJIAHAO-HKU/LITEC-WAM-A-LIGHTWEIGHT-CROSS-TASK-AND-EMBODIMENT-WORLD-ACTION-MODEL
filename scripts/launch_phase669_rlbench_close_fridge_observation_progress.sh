#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST="$ROOT/manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
DATA="$ROOT/data/rlbench_mt15_rgbd_close_fridge_trainselect_v1"
POINTS="$ROOT/data/rlbench_mt15_point_cache_close_fridge_g16_v1"
ROUTES="$ROOT/results/phase661_rlbench_close_fridge_point_route"
OUT="$ROOT/results/phase669_rlbench_close_fridge_observation_progress"

mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"

run_seed() {
  local seed="$1"
  local route="$ROUTES/seed_$seed/route_best.pt"
  local progress_out="$OUT/seed_$seed/progress"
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
for seed in 20260929 20260930 20261001; do
  run_seed "$seed" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
"$PYTHON" "$ROOT/scripts/select_phase669_rlbench_close_fridge_observation_progress.py"
exit "$status"

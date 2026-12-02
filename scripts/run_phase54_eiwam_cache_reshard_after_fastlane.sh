#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
FAST_DIRS=(
  results/phase54_eiwam_arx5_fastlane_firststep_s4000
  results/phase54_eiwam_arx5_fastlane_lr3e4_fs4_s4000
  results/phase54_eiwam_arx5_fastlane_lr5e5_fs4_s4000
  results/phase54_eiwam_arx5_fastlane_lr1e4_fs8_s4000
  results/phase54_eiwam_arx5_fastlane_lr2e4_fs6_s4000
)

while true; do
  ready=1
  for directory in "${FAST_DIRS[@]}"; do
    [[ -f "$directory/summary.json" ]] || ready=0
  done
  [[ "$ready" == 1 ]] && break
  sleep 30
done

# Stop only the eager 8-shard prefetch supervisor and its direct workers.
mapfile -t old_supervisors < <(
  pgrep -f '^bash scripts/run_phase54_eiwam_full_cache_prefetch.sh$' || true
)
for supervisor in "${old_supervisors[@]}"; do
  mapfile -t children < <(pgrep -P "$supervisor" || true)
  ((${#children[@]} == 0)) || kill -TERM "${children[@]}" 2>/dev/null || true
  kill -TERM "$supervisor" 2>/dev/null || true
done

for _ in $(seq 1 30); do
  if ! pgrep -f 'precompute_arx5_visual_features.py.*robochallenge_arx5_eiwam_v1.json' >/dev/null; then
    break
  fi
  sleep 2
done
if pgrep -f 'precompute_arx5_visual_features.py.*robochallenge_arx5_eiwam_v1.json' >/dev/null; then
  echo "old cache workers did not stop cleanly" >&2
  exit 1
fi

cache_real=$(readlink -f "$CACHE")
expected=/root/blockdata/SparseRoute-WAM-Paper/data/robochallenge_arx5_phase52_visual_cache
if [[ "$cache_real" != "$expected" ]]; then
  echo "refusing temporary cleanup outside expected cache: $cache_real" >&2
  exit 1
fi
find "$cache_real" -type f -name '*.tmp.npy' -delete

pids=()
for shard in $(seq 0 13); do
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 "$PYTHON" \
    scripts/precompute_arx5_visual_features.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" --output-root "$CACHE" \
    --tasks hang_the_cup press_the_button wipe_the_table --splits train val \
    --batch-size 256 --num-shards 14 --shard-index "$shard" \
    > "/tmp/eiwam_full_cache_reshard14_${shard}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"

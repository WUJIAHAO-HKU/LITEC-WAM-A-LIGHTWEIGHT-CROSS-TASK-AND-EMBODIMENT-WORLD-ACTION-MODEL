#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v2_5tasks.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASK=water_the_flowers

is_running() {
  local stat
  stat="$(ps -o stat= -p "$1" 2>/dev/null || true)"
  [[ -n "$stat" && "${stat:0:1}" != Z ]]
}

while :; do
  active=0
  for shard in 0 1 2 3; do
    pid="$(cat "/tmp/eiwam_water_cache_${shard}.pid")"
    if is_running "$pid"; then
      active=$((active + 1))
    fi
  done
  [[ "$active" -eq 0 ]] && break
  sleep 10
done

if grep -EHiq 'traceback|error|exception|failed' /tmp/eiwam_water_cache_[0-3].log; then
  grep -EHi 'traceback|error|exception|failed' /tmp/eiwam_water_cache_[0-3].log >&2
  exit 1
fi

pids=()
for shard in 4 5 6 7; do
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
    scripts/precompute_arx5_visual_features.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" --output-root "$CACHE" \
    --tasks "$TASK" --splits train val test --batch-size 256 \
    --num-shards 8 --shard-index "$shard" \
    > "/tmp/eiwam_water_cache_${shard}.log" 2>&1 &
  echo "$!" > "/tmp/eiwam_water_cache_${shard}.pid"
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
[[ "$status" -eq 0 ]]

expected_episodes="$($PYTHON - <<'PY'
import json
d = json.load(open("manifests/robochallenge_arx5_eiwam_v2_5tasks.json"))
print(sum(1 for row in d["episodes"] if row["task"] == "water_the_flowers"))
PY
)"
cached_episodes="$(find "$CACHE/$TASK" -type f -name '*.npy' | wc -l)"
if [[ "$cached_episodes" -ne "$expected_episodes" ]]; then
  echo "Water cache incomplete: $cached_episodes/$expected_episodes" >&2
  exit 1
fi

bash scripts/run_phase69_eiwam_water_expert_sweep.sh

#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
DATASET=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RoboChallenge/datasets/Table30v2_ARX5_real
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
ARRANGE_STAGING=data/robochallenge_arx5_arrange_visual_cache_staging
ARRANGE_PRELOAD_MARKER=results/phase71_arrange_preload.complete
PICK_PIPELINE_PID="$(cat /tmp/eiwam_phase70_pick_pipeline.pid)"

while [[ ! -e results/phase70_eiwam_pick_expert_sweep.complete ]]; do
  stat="$(ps -o stat= -p "$PICK_PIPELINE_PID" 2>/dev/null || true)"
  if [[ -z "$stat" || "${stat:0:1}" == Z ]]; then
    echo "Pick pipeline ended without a completion marker" >&2
    exit 1
  fi
  sleep 20
done

if [[ -e /tmp/eiwam_phase71_arrange_preload.pid ]]; then
  preload_pid="$(cat /tmp/eiwam_phase71_arrange_preload.pid)"
  while true; do
    preload_stat="$(ps -o stat= -p "$preload_pid" 2>/dev/null || true)"
    if [[ -z "$preload_stat" || "${preload_stat:0:1}" == Z ]]; then break; fi
    sleep 20
  done
fi

if [[ -e "$ARRANGE_PRELOAD_MARKER" ]]; then
  if [[ -e "$CACHE/arrange_flowers" ]]; then
    echo "Main cache already contains arrange_flowers; refusing to overwrite" >&2
    exit 1
  fi
  if [[ ! -d "$ARRANGE_STAGING/arrange_flowers" ]]; then
    echo "Arrange preload marker exists without its cache directory" >&2
    exit 1
  fi
  mv "$ARRANGE_STAGING/arrange_flowers" "$CACHE/arrange_flowers"
else
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
    scripts/stream_cache_arx5_hf_task.py \
    --repo-id RoboChallenge/task_table30v2_arrange_flowers \
    --task arrange_flowers --base-checkpoint "$BASE" \
    --dataset-root "$DATASET" --output-root "$CACHE" \
    --temp-root /root/blockdata1/eiwam_stream_cache --batch-size 256 --cache-workers 4
fi

env PYTHONPATH=src "$PYTHON" scripts/build_robochallenge_arx5_manifest.py \
  --dataset-root "$DATASET" \
  --output manifests/robochallenge_arx5_eiwam_v4_7tasks.json \
  --tasks turn_on_the_light_switch hang_the_cup press_the_button wipe_the_table \
          water_the_flowers pick_out_the_green_blocks arrange_flowers \
  --normalization-source manifests/robochallenge_arx5_eiwam_v3_6tasks.json \
  --visual-cache-root "$CACHE"

"$PYTHON" - <<'PY'
import json
old = json.load(open("manifests/robochallenge_arx5_eiwam_v3_6tasks.json"))
new = json.load(open("manifests/robochallenge_arx5_eiwam_v4_7tasks.json"))
assert new["tasks"][:len(old["tasks"])] == old["tasks"]
assert new["normalization"] == old["normalization"]
assert new["online_state_calibration"] == old["online_state_calibration"]
assert new["temporal_contract"] == old["temporal_contract"]
assert [e for e in new["episodes"] if e["task"] in old["tasks"]] == old["episodes"]
counts = new["counts"]["arrange_flowers"]
assert all(counts.get(split, 0) > 0 for split in ("train", "val", "test"))
rows = [e for e in new["episodes"] if e["task"] == "arrange_flowers"]
assert rows and all(e.get("visual_source") == "verified_frozen_visual_cache" for e in rows)
print({"arrange_episodes": len(rows), "counts": counts, "prefix_preserved": True})
PY

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
  scripts/precompute_arx5_visual_features.py \
  --manifest manifests/robochallenge_arx5_eiwam_v4_7tasks.json \
  --base-checkpoint "$BASE" --output-root "$CACHE" \
  --tasks arrange_flowers --max-episodes 1 --batch-size 256

bash scripts/run_phase71_eiwam_arrange_expert_sweep.sh

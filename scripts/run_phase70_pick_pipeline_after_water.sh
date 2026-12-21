#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
DATASET=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RoboChallenge/datasets/Table30v2_ARX5_real
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
WATER_PIPELINE_PID="$(cat /tmp/eiwam_phase69_water_pipeline.pid)"

while [[ ! -e results/phase69_eiwam_water_expert_sweep.complete ]]; do
  stat="$(ps -o stat= -p "$WATER_PIPELINE_PID" 2>/dev/null || true)"
  if [[ -z "$stat" || "${stat:0:1}" == Z ]]; then
    echo "Water pipeline ended without a completion marker" >&2
    exit 1
  fi
  sleep 20
done

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
  scripts/stream_cache_arx5_hf_task.py \
  --repo-id RoboChallenge/task_table30v2_pick_out_the_green_blocks \
  --task pick_out_the_green_blocks --base-checkpoint "$BASE" \
  --dataset-root "$DATASET" --output-root "$CACHE" \
  --temp-root /root/blockdata1/eiwam_stream_cache --batch-size 256 --cache-workers 4

env PYTHONPATH=src "$PYTHON" scripts/build_robochallenge_arx5_manifest.py \
  --dataset-root "$DATASET" \
  --output manifests/robochallenge_arx5_eiwam_v3_6tasks.json \
  --tasks turn_on_the_light_switch hang_the_cup press_the_button wipe_the_table \
          water_the_flowers pick_out_the_green_blocks \
  --normalization-source manifests/robochallenge_arx5_eiwam_v2_5tasks.json \
  --visual-cache-root "$CACHE"

"$PYTHON" - <<'PY'
import json
old = json.load(open("manifests/robochallenge_arx5_eiwam_v2_5tasks.json"))
new = json.load(open("manifests/robochallenge_arx5_eiwam_v3_6tasks.json"))
assert new["tasks"][:len(old["tasks"])] == old["tasks"]
assert new["normalization"] == old["normalization"]
assert new["online_state_calibration"] == old["online_state_calibration"]
assert new["temporal_contract"] == old["temporal_contract"]
assert [e for e in new["episodes"] if e["task"] in old["tasks"]] == old["episodes"]
counts = new["counts"]["pick_out_the_green_blocks"]
assert all(counts.get(split, 0) > 0 for split in ("train", "val", "test"))
pick = [e for e in new["episodes"] if e["task"] == "pick_out_the_green_blocks"]
assert pick and all(e.get("visual_source") == "verified_frozen_visual_cache" for e in pick)
print({"pick_episodes": len(pick), "counts": counts, "prefix_preserved": True})
PY

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
  scripts/precompute_arx5_visual_features.py \
  --manifest manifests/robochallenge_arx5_eiwam_v3_6tasks.json \
  --base-checkpoint "$BASE" --output-root "$CACHE" \
  --tasks pick_out_the_green_blocks --max-episodes 1 --batch-size 256

bash scripts/run_phase70_eiwam_pick_expert_sweep.sh

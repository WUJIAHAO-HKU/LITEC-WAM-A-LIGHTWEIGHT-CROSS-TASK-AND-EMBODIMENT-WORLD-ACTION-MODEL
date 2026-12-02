#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASK=turn_on_the_light_switch
NEW=results/phase53_eiwam_light_full_firststep_s3000
REFERENCE=results/phase53_eiwam_light_firststep_s1000

while [[ ! -f "$NEW/summary.json" || ! -f "$NEW/adapter_best.pt" || ! -f "$NEW/adapter_best_firststep.pt" || ! -f "$NEW/adapter_latest.pt" ]]; do
  sleep 30
done

COMMON=(
  --manifest "$MANIFEST" --base-checkpoint "$BASE"
  --feature-cache-root "$CACHE" --split val --tasks "$TASK"
  --anchor-weights 1.0 --state-mode calibrated-derived
  --batch-size 64 --workers 4 --max-windows 4096
  --joint-thresholds 0.03 0.05 0.08 0.10
  --gripper-thresholds 0.0005 0.001 0.002
)

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
  "${COMMON[@]}" --adapter-checkpoint "$NEW/adapter_best.pt" \
  --output "$NEW/strict_val_best.json" > /tmp/eiwam_light_best_eval.log 2>&1

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
  "${COMMON[@]}" --adapter-checkpoint "$NEW/adapter_latest.pt" \
  --output "$NEW/strict_val_latest.json" > /tmp/eiwam_light_latest_eval.log 2>&1

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
  "${COMMON[@]}" --adapter-checkpoint "$NEW/adapter_best_firststep.pt" \
  --output "$NEW/strict_val_best_firststep.json" > /tmp/eiwam_light_best_firststep_eval.log 2>&1

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
  "${COMMON[@]}" --adapter-checkpoint "$REFERENCE/adapter_best.pt" \
  --output "$NEW/strict_val_reference.json" > /tmp/eiwam_light_reference_eval.log 2>&1

env NEW_DIR="$NEW" REFERENCE_DIR="$REFERENCE" "$PYTHON" - <<'PY'
import json
import os
import shutil
from pathlib import Path

new_dir = Path(os.environ["NEW_DIR"])
reference_dir = Path(os.environ["REFERENCE_DIR"])
new_summary = json.loads((new_dir / "summary.json").read_text())
new_best = json.loads((new_dir / "strict_val_best.json").read_text())
new_latest = json.loads((new_dir / "strict_val_latest.json").read_text())
new_best_firststep = json.loads((new_dir / "strict_val_best_firststep.json").read_text())
reference = json.loads((new_dir / "strict_val_reference.json").read_text())

def metrics(payload):
    overall = payload["results"]["1.0"]["overall"]
    return {
        "normalized_action_mae": overall["normalized_action_mae"],
        "normalized_first_joint_mae": overall["normalized_first_joint_mae"],
        "native_joint_mae": overall["native_joint_mae"],
        "windows": payload["windows"],
        "cached_episodes": payload["cached_episodes"],
    }

reference_metrics = metrics(reference)
candidates = {
    "full_light_best": (new_dir / "adapter_best.pt", metrics(new_best)),
    "full_light_best_firststep": (
        new_dir / "adapter_best_firststep.pt", metrics(new_best_firststep)
    ),
    "full_light_latest": (new_dir / "adapter_latest.pt", metrics(new_latest)),
    "reference_firststep": (reference_dir / "adapter_best.pt", reference_metrics),
}
eligible = {
    name: value for name, value in candidates.items()
    if name == "reference_firststep"
    or (
        bool(new_summary.get("base_fingerprint_unchanged"))
        and value[1]["native_joint_mae"]
            <= reference_metrics["native_joint_mae"] * 1.03
    )
}
selected_name = min(
    eligible,
    key=lambda name: eligible[name][1]["normalized_first_joint_mae"],
)
source, selected_metrics = candidates[selected_name]
destination = new_dir / "adapter_selected.pt"
shutil.copy2(source, destination)
selection = {
    "schema": "sparseroute-wam.ei-arx5-strict-selection.v1",
    "primary_metric": "normalized_first_joint_mae",
    "native_joint_non_regression_tolerance": 0.03,
    "candidates": {name: value[1] for name, value in candidates.items()},
    "eligible_candidates": sorted(eligible),
    "new_base_fingerprint_unchanged": bool(new_summary.get("base_fingerprint_unchanged")),
    "selected": selected_name,
    "selected_metrics": selected_metrics,
    "selected_source": str(source.resolve()),
    "selected_checkpoint": str(destination.resolve()),
}
(new_dir / "strict_selection.json").write_text(
    json.dumps(selection, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(selection, indent=2))
PY

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/benchmark_eiwam_online.py \
  --base-checkpoint "$BASE" --adapter-checkpoint "$NEW/adapter_selected.pt" \
  --manifest "$MANIFEST" --task "$TASK" --iterations 20 \
  > "$NEW/online_benchmark_contended.json"

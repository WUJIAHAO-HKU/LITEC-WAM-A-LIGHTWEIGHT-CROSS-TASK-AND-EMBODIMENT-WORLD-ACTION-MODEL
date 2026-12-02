#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v4_7tasks.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASK=arrange_flowers
OUT=results/phase71y_eiwam_arrange_val_mixer
ADAPTER=results/phase71_eiwam_arrange_lr1e4_native16_s2500/adapter_latest.pt
STATE=results/phase71p_eiwam_arrange_action_refine/calibrations/w131072.json
PLAN=results/phase71q_eiwam_arrange_plan_history_refine/calibrations/w262144.json

mkdir -p "$OUT"
env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
  scripts/select_eiwam_val_dimension_mixer.py \
  --manifest "$MANIFEST" --base-checkpoint "$BASE" \
  --adapter-checkpoint "$ADAPTER" --feature-cache-root "$CACHE" \
  --state-calibration "$STATE" --plan-calibration "$PLAN" \
  --task "$TASK" --max-windows 4096 --batch-size 128 \
  --output "$OUT/calibration_selected.json" \
  > /tmp/eiwam_phase71y_search.log 2>&1

evaluate_split() {
  local split="$1"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --adapter-checkpoint "$ADAPTER" --feature-cache-root "$CACHE" \
    --split "$split" --tasks "$TASK" --anchor-weights 1.0 \
    --state-mode calibrated-derived --batch-size 128 --workers 0 \
    --max-windows 4096 --primary-only \
    --joint-thresholds 0.08 --gripper-thresholds 0.002 \
    --gripper-calibration "$OUT/calibration_selected.json" \
    --output "$OUT/strict_${split}_full_4096.json" \
    > "/tmp/eiwam_phase71y_${split}_eval.log" 2>&1
}

evaluate_split val
val_rate="$($PYTHON -c 'import json,sys; d=json.load(open(sys.argv[1]))["results"]["1.0"]["offline_replay_proxy_by_task"]["arrange_flowers"]["joint_0.08_gripper_0.002"]; print(d["episode_95pct_first_step_pass_rate"])' "$OUT/strict_val_full_4096.json")"
if ! "$PYTHON" -c 'import sys; raise SystemExit(0 if float(sys.argv[1]) >= 0.92 else 1)' "$val_rate"; then
  OUT="$OUT" VAL_RATE="$val_rate" "$PYTHON" - <<'PY'
import json
import os
from pathlib import Path
out = Path(os.environ["OUT"])
(out / "selection.json").write_text(json.dumps({
    "schema": "sparseroute-wam.arrange-val-mixer-selection.v1",
    "selection_split": "val", "test_used": False,
    "selected": {"val": {"episode_pass_0.08rad_2mm": float(os.environ["VAL_RATE"])}},
}, indent=2) + "\n")
PY
  exit 0
fi

evaluate_split test

cp "$ADAPTER" "$OUT/adapter_selected.pt"
OUT="$OUT" "$PYTHON" - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["OUT"])
rates = {}
for split in ("val", "test"):
    result = json.load(open(out / f"strict_{split}_full_4096.json"))["results"]["1.0"]
    row = result["offline_replay_proxy_by_task"]["arrange_flowers"]["joint_0.08_gripper_0.002"]
    rates[split] = {
        "episode_pass_0.08rad_2mm": row["episode_95pct_first_step_pass_rate"],
        "window_pass_0.08rad_2mm": row["first_step_window_pass_rate"],
    }
(out / "selection.json").write_text(json.dumps({
    "schema": "sparseroute-wam.arrange-val-mixer-selection.v1",
    "selection_split": "val", "final_evaluation_split": "test",
    "selected": rates,
}, indent=2) + "\n")
print(json.dumps(rates, indent=2))
if min(rates["val"]["episode_pass_0.08rad_2mm"], rates["test"]["episode_pass_0.08rad_2mm"]) >= 0.92:
    Path("results/phase71_arrange_ready_for_full7.complete").touch()
PY

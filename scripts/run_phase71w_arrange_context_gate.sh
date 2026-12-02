#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v4_7tasks.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASK=arrange_flowers
OUT=results/phase71w_eiwam_arrange_context_gate
ADAPTER=results/phase71_eiwam_arrange_lr1e4_native16_s2500/adapter_latest.pt
STATE=results/phase71p_eiwam_arrange_action_refine/calibrations/w131072.json
PLAN=results/phase71q_eiwam_arrange_plan_history_refine/calibrations/w262144.json

mkdir -p "$OUT"
if [[ ! -s "$OUT/calibration_selected.json" ]]; then
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
    scripts/fit_eiwam_gated_action_mixer.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --adapter-checkpoint "$ADAPTER" --feature-cache-root "$CACHE" \
    --state-calibration "$STATE" --plan-calibration "$PLAN" \
    --task "$TASK" --max-windows 262144 --batch-size 256 --epochs 50 \
    --include-context --tail-fraction 0.20 \
    --output "$OUT/calibration_selected.json" \
    > /tmp/eiwam_phase71w_fit.log 2>&1
fi

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
  --manifest "$MANIFEST" --base-checkpoint "$BASE" \
  --adapter-checkpoint "$ADAPTER" --feature-cache-root "$CACHE" \
  --split val --tasks "$TASK" --anchor-weights 1.0 \
  --state-mode calibrated-derived --batch-size 128 --workers 0 \
  --max-windows 4096 --primary-only \
  --joint-thresholds 0.08 --gripper-thresholds 0.002 \
  --gripper-calibration "$OUT/calibration_selected.json" \
  --output "$OUT/strict_val_full_4096.json" \
  > /tmp/eiwam_phase71w_eval.log 2>&1

cp "$ADAPTER" "$OUT/adapter_selected.pt"
OUT="$OUT" "$PYTHON" - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["OUT"])
result = json.load(open(out / "strict_val_full_4096.json"))["results"]["1.0"]
row = result["offline_replay_proxy_by_task"]["arrange_flowers"]["joint_0.08_gripper_0.002"]
selected = {
    "episode_pass_0.08rad_2mm": row["episode_95pct_first_step_pass_rate"],
    "window_pass_0.08rad_2mm": row["first_step_window_pass_rate"],
}
(out / "selection.json").write_text(json.dumps({
    "schema": "sparseroute-wam.arrange-context-gate-selection.v1",
    "selection_split": "val", "test_used": False, "selected": selected,
}, indent=2) + "\n")
print(json.dumps(selected, indent=2))
if selected["episode_pass_0.08rad_2mm"] >= 0.92:
    Path("results/phase71_arrange_ready_for_full7.complete").touch()
PY

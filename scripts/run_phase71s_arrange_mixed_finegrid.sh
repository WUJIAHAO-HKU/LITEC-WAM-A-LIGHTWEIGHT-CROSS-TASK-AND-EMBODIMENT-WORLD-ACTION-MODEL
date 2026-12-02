#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v4_7tasks.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASK=arrange_flowers
OUT=results/phase71s_eiwam_arrange_mixed_action_finegrid
ADAPTER=results/phase71_eiwam_arrange_lr1e4_native16_s2500/adapter_latest.pt
STATE=results/phase71p_eiwam_arrange_action_refine/calibrations/w131072.json
PLAN=results/phase71q_eiwam_arrange_plan_history_refine/calibrations/w262144.json

mkdir -p "$OUT/calibrations" "$OUT/evaluations"
for percent in 35 40 45 55 60 65; do
  state_weight="0.${percent}"
  plan_weight="0.$((100 - percent))"
  env PYTHONPATH=src "$PYTHON" scripts/make_eiwam_action_mlp_ensemble.py \
    --inputs "$STATE" "$PLAN" --weights "$state_weight" "$plan_weight" \
    --output "$OUT/calibrations/p${percent}.json" > /dev/null
done

run_eval() {
  local percent="$1"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --adapter-checkpoint "$ADAPTER" --feature-cache-root "$CACHE" \
    --split val --tasks "$TASK" --anchor-weights 1.0 \
    --state-mode calibrated-derived --batch-size 128 --workers 0 \
    --max-windows 4096 --primary-only \
    --joint-thresholds 0.03 0.05 0.08 0.10 \
    --gripper-thresholds 0.0005 0.001 0.002 \
    --gripper-calibration "$OUT/calibrations/p${percent}.json" \
    --output "$OUT/evaluations/p${percent}.json" \
    > "/tmp/eiwam_phase71s_eval_p${percent}.log" 2>&1
}

pids=()
for percent in 35 40 45 55; do run_eval "$percent" & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
pids=()
for percent in 60 65; do run_eval "$percent" & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done

OUT="$OUT" ADAPTER="$ADAPTER" "$PYTHON" - <<'PY'
import json
import os
import shutil
from pathlib import Path

out = Path(os.environ["OUT"])
task = "arrange_flowers"
rows = []
for evaluation in sorted((out / "evaluations").glob("*.json")):
    result = json.load(open(evaluation))["results"]["1.0"]
    proxy = result["offline_replay_proxy_by_task"][task]
    deploy = proxy["joint_0.08_gripper_0.002"]
    strict = proxy["joint_0.05_gripper_0.0005"]
    rows.append({
        "name": evaluation.stem,
        "evaluation": str(evaluation),
        "calibration": str(out / "calibrations" / evaluation.name),
        "episode_pass_0.08rad_2mm": deploy["episode_95pct_first_step_pass_rate"],
        "window_pass_0.08rad_2mm": deploy["first_step_window_pass_rate"],
        "episode_pass_0.05rad_0.5mm": strict["episode_95pct_first_step_pass_rate"],
        "window_pass_0.05rad_0.5mm": strict["first_step_window_pass_rate"],
    })
selected = max(rows, key=lambda row: (
    row["episode_pass_0.08rad_2mm"], row["window_pass_0.08rad_2mm"],
    row["episode_pass_0.05rad_0.5mm"], row["window_pass_0.05rad_0.5mm"],
))
shutil.copy2(os.environ["ADAPTER"], out / "adapter_selected.pt")
shutil.copy2(selected["calibration"], out / "calibration_selected.json")
shutil.copy2(selected["evaluation"], out / "strict_val_full_4096.json")
with open(out / "selection.json", "w") as handle:
    json.dump({
        "schema": "sparseroute-wam.arrange-fixed-mixed-action-finegrid.v1",
        "selection_split": "val", "test_used": False,
        "selected": selected, "candidates": rows,
    }, handle, indent=2)
print(selected["episode_pass_0.08rad_2mm"])
PY

rate="$($PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["episode_pass_0.08rad_2mm"])' "$OUT/selection.json")"
if "$PYTHON" -c 'import sys; raise SystemExit(0 if float(sys.argv[1]) >= 0.92 else 1)' "$rate"; then
  echo "Arrange fine-grid mixed residual reached the gate: $rate"
  touch results/phase71_arrange_ready_for_full7.complete
else
  echo "Arrange remains below the gate after fine-grid mixed residual: $rate" >&2
fi

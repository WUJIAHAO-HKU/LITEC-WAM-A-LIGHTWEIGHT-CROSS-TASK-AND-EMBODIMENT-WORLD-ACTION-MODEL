#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v4_7tasks.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASK=arrange_flowers
ADAPTER=results/phase71_eiwam_arrange_lr1e4_native16_s2500/adapter_latest.pt
SOURCE=results/phase71u_eiwam_arrange_dynamic_gate/calibration_selected.json
OUT=results/phase71v_eiwam_arrange_shrunk_gate
mkdir -p "$OUT/calibrations"

SOURCE="$SOURCE" OUT="$OUT" "$PYTHON" - <<'PY'
import json
import os
from pathlib import Path

source = json.load(open(os.environ["SOURCE"]))
out = Path(os.environ["OUT"]) / "calibrations"
for strength in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875):
    payload = json.loads(json.dumps(source))
    payload["selected"]["gate_strength"] = strength
    payload["selected"]["gate_center"] = [0.5] * 7
    (out / f"strength_{strength:.3f}.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
PY

pids=()
for calibration in "$OUT"/calibrations/*.json; do
  name="$(basename "$calibration" .json)"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --adapter-checkpoint "$ADAPTER" --feature-cache-root "$CACHE" \
    --split val --tasks "$TASK" --anchor-weights 1.0 \
    --state-mode calibrated-derived --batch-size 128 --workers 0 \
    --max-windows 4096 --primary-only \
    --joint-thresholds 0.08 --gripper-thresholds 0.002 \
    --gripper-calibration "$calibration" \
    --output "$OUT/${name}.json" \
    > "/tmp/eiwam_phase71v_${name}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

OUT="$OUT" ADAPTER="$ADAPTER" "$PYTHON" - <<'PY'
import json
import os
import shutil
from pathlib import Path

out = Path(os.environ["OUT"])
rows = []
for path in sorted(out.glob("strength_*.json")):
    result = json.load(open(path))["results"]["1.0"]
    row = result["offline_replay_proxy_by_task"]["arrange_flowers"]["joint_0.08_gripper_0.002"]
    strength = float(path.stem.split("_")[1])
    rows.append({
        "strength": strength,
        "episode_pass_0.08rad_2mm": row["episode_95pct_first_step_pass_rate"],
        "window_pass_0.08rad_2mm": row["first_step_window_pass_rate"],
    })
selected = max(rows, key=lambda row: (
    row["episode_pass_0.08rad_2mm"], row["window_pass_0.08rad_2mm"]
))
source = out / "calibrations" / f"strength_{selected['strength']:.3f}.json"
shutil.copy2(source, out / "calibration_selected.json")
shutil.copy2(os.environ["ADAPTER"], out / "adapter_selected.pt")
(out / "selection.json").write_text(json.dumps({
    "schema": "sparseroute-wam.arrange-shrunk-gate-selection.v1",
    "selection_split": "val", "test_used": False,
    "candidates": rows, "selected": selected,
}, indent=2) + "\n")
print(json.dumps(selected, indent=2))
if selected["episode_pass_0.08rad_2mm"] >= 0.92:
    Path("results/phase71_arrange_ready_for_full7.complete").touch()
PY

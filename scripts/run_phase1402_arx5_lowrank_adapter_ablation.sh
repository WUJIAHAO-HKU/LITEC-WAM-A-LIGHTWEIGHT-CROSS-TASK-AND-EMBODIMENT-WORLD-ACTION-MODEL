#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
SOURCE="$ROOT/results/phase72_eiwam_full_arx5_selection"
OUT=/root/blockdata1/eiwam_paper_ablation/phase1402_arx5_lowrank_zero
MANIFEST="$ROOT/manifests/robochallenge_arx5_eiwam_v4_7tasks.json"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
CACHE="$ROOT/data/robochallenge_arx5_phase52_visual_cache"
TASKS=(turn_on_the_light_switch hang_the_cup press_the_button wipe_the_table water_the_flowers pick_out_the_green_blocks arrange_flowers)
mkdir -p "$OUT/adapters" "$OUT/eval"

env PYTHONPATH="$ROOT/src" "$PY" - "$SOURCE/task_adapter_map.json" "$OUT/adapters" <<'PY'
import json
import sys
from pathlib import Path
import torch

source_map = json.load(open(sys.argv[1], encoding="utf-8"))
output_root = Path(sys.argv[2])
zero_keys = (
    "arx5_view_adapter.up.weight",
    "arx5_context_adapter.up.weight",
    "arx5_world_adapter.up.weight",
)
for task, source in source_map.items():
    # The ARX5 evaluation environment still ships a pre-2.0 PyTorch whose
    # torch.load does not accept weights_only.  Keep the load explicit on new
    # versions while remaining compatible with that audited environment.
    try:
        payload = torch.load(source, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(source, map_location="cpu")
    for key in zero_keys:
        payload["adapter"][key].zero_()
    payload["ablation"] = {
        "kind": "zero_low_rank_residual_adapters",
        "zeroed_keys": list(zero_keys),
        "source": source,
    }
    torch.save(payload, output_root / f"{task}.pt")
PY

pids=()
for task in "${TASKS[@]}"; do
  calibration="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]) or "")' "$SOURCE/task_gripper_calibration_map.json" "$task")"
  calibration_args=()
  [[ -z "$calibration" ]] || calibration_args+=(--gripper-calibration "$calibration")
  env PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES=0 "$PY" "$ROOT/scripts/evaluate_eiwam_arx5.py" \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --adapter-checkpoint "$OUT/adapters/${task}.pt" --feature-cache-root "$CACHE" \
    --split val --tasks "$task" --anchor-weights 1.0 \
    --state-mode calibrated-derived --batch-size 128 --workers 0 \
    --max-windows 4096 --primary-only \
    --joint-thresholds 0.03 0.05 0.08 0.10 \
    --gripper-thresholds 0.0005 0.001 0.002 \
    "${calibration_args[@]}" --output "$OUT/eval/${task}.json" \
    >"$OUT/eval/${task}.log" 2>&1 &
  pids+=("$!")
  if [[ "${#pids[@]}" -eq 4 ]]; then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
done
for pid in "${pids[@]}"; do wait "$pid"; done

python3 "$ROOT/scripts/aggregate_phase1402_arx5_adapter_ablation.py" \
  --baseline "$SOURCE/strict_full7_report.json" --ablation-root "$OUT/eval" \
  --output "$OUT/summary.json"
touch "$OUT/complete"

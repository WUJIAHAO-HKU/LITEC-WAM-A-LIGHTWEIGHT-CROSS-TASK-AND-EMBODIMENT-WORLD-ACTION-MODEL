#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v4_7tasks.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASK=arrange_flowers
OUT=results/phase71o_eiwam_arrange_gripper_refine
PIPELINE_PID="$(cat /tmp/eiwam_phase71_arrange_pipeline.pid)"

while [[ ! -e results/phase71_eiwam_arrange_expert_sweep.complete ]]; do
  stat="$(ps -o stat= -p "$PIPELINE_PID" 2>/dev/null || true)"
  if [[ -z "$stat" || "${stat:0:1}" == Z ]]; then
    echo "Arrange pipeline ended without the expert-sweep marker" >&2
    exit 1
  fi
  sleep 20
done

mkdir -p "$OUT/preselection" "$OUT/calibrations" "$OUT/evaluations"
env PYTHONPATH=src "$PYTHON" scripts/select_eiwam_full_arx5_experts.py \
  --output-dir "$OUT/preselection" > /tmp/eiwam_phase71o_preselection.log 2>&1

adapter="$($PYTHON - <<'PY'
import json
print(json.load(open("results/phase71o_eiwam_arrange_gripper_refine/preselection/raw_task_adapter_map.json"))["arrange_flowers"])
PY
)"
raw_rate="$($PYTHON - <<'PY'
import json
d = json.load(open("results/phase71o_eiwam_arrange_gripper_refine/preselection/selection.json"))
row = d["tasks"]["arrange_flowers"]
selected = next(x for x in row["candidates"] if x["name"] == row["selected"])
print(selected["metrics"]["episode_pass_0.08rad_2mm"])
PY
)"

if "$PYTHON" -c 'import sys; raise SystemExit(0 if float(sys.argv[1]) >= 0.92 else 1)' "$raw_rate"; then
  echo "Arrange raw expert reached the gate: $raw_rate"
  touch results/phase71_arrange_ready_for_full7.complete
  exit 0
fi

pids=()
for windows in 65536 131072 262144; do
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
    scripts/fit_eiwam_gripper_residual_mlp.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --adapter-checkpoint "$adapter" --feature-cache-root "$CACHE" \
    --task "$TASK" --max-windows "$windows" --batch-size 256 --epochs 80 \
    --output "$OUT/calibrations/w${windows}.json" \
    > "/tmp/eiwam_phase71o_fit_w${windows}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

make_ensemble() {
  local name="$1"
  shift
  local inputs=()
  local weights=()
  while [[ "$#" -gt 0 ]]; do
    inputs+=("$OUT/calibrations/w${1}.json")
    weights+=(1)
    shift
  done
  env PYTHONPATH=src "$PYTHON" scripts/make_eiwam_gripper_mlp_ensemble.py \
    --inputs "${inputs[@]}" --weights "${weights[@]}" \
    --output "$OUT/calibrations/${name}.json" > /dev/null
}

make_ensemble ens_65_131 65536 131072
make_ensemble ens_65_262 65536 262144
make_ensemble ens_131_262 131072 262144
make_ensemble ens_all 65536 131072 262144

calibrations=(w65536 w131072 w262144 ens_65_131 ens_65_262 ens_131_262 ens_all)
pids=()
for name in "${calibrations[@]}"; do
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --adapter-checkpoint "$adapter" --feature-cache-root "$CACHE" \
    --split val --tasks "$TASK" --anchor-weights 1.0 \
    --state-mode calibrated-derived --batch-size 128 --workers 0 \
    --max-windows 4096 --primary-only \
    --joint-thresholds 0.03 0.05 0.08 0.10 \
    --gripper-thresholds 0.0005 0.001 0.002 \
    --gripper-calibration "$OUT/calibrations/${name}.json" \
    --output "$OUT/evaluations/${name}.json" \
    > "/tmp/eiwam_phase71o_eval_${name}.log" 2>&1 &
  pids+=("$!")
  if [[ "${#pids[@]}" -eq 4 ]]; then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
done
for pid in "${pids[@]}"; do wait "$pid"; done

ADAPTER="$adapter" "$PYTHON" - <<'PY'
import json
import os
import shutil
from pathlib import Path

out = Path("results/phase71o_eiwam_arrange_gripper_refine")
task = "arrange_flowers"
rows = []
for evaluation in sorted((out / "evaluations").glob("*.json")):
    payload = json.load(open(evaluation))
    result = payload["results"]["1.0"]
    proxy = result["offline_replay_proxy_by_task"][task]
    deploy = proxy["joint_0.08_gripper_0.002"]
    strict_gripper = proxy["joint_0.08_gripper_0.001"]
    strict = proxy["joint_0.05_gripper_0.0005"]
    rows.append(
        {
            "name": evaluation.stem,
            "evaluation": str(evaluation),
            "calibration": str(out / "calibrations" / evaluation.name),
            "episode_pass_0.08rad_2mm": deploy["episode_95pct_first_step_pass_rate"],
            "window_pass_0.08rad_2mm": deploy["first_step_window_pass_rate"],
            "episode_pass_0.08rad_1mm": strict_gripper["episode_95pct_first_step_pass_rate"],
            "window_pass_0.08rad_1mm": strict_gripper["first_step_window_pass_rate"],
            "episode_pass_0.05rad_0.5mm": strict["episode_95pct_first_step_pass_rate"],
            "window_pass_0.05rad_0.5mm": strict["first_step_window_pass_rate"],
        }
    )

def score(row):
    return tuple(row[key] for key in (
        "episode_pass_0.08rad_2mm",
        "window_pass_0.08rad_2mm",
        "episode_pass_0.08rad_1mm",
        "window_pass_0.08rad_1mm",
        "episode_pass_0.05rad_0.5mm",
        "window_pass_0.05rad_0.5mm",
    ))

selected = max(rows, key=score)
shutil.copy2(os.environ["ADAPTER"], out / "adapter_selected.pt")
shutil.copy2(selected["calibration"], out / "calibration_selected.json")
shutil.copy2(selected["evaluation"], out / "strict_val_full_4096.json")
json.dump(
    {
        "schema": "sparseroute-wam.arrange-train-only-gripper-selection.v1",
        "selection_split": "val",
        "test_used": False,
        "adapter": os.environ["ADAPTER"],
        "selected": selected,
        "candidates": rows,
    },
    open(out / "selection.json", "w"),
    indent=2,
)
print(selected["episode_pass_0.08rad_2mm"])
PY

refined_rate="$($PYTHON -c 'import json; print(json.load(open("results/phase71o_eiwam_arrange_gripper_refine/selection.json"))["selected"]["episode_pass_0.08rad_2mm"])')"
if "$PYTHON" -c 'import sys; raise SystemExit(0 if float(sys.argv[1]) >= 0.92 else 1)' "$refined_rate"; then
  echo "Arrange refined expert reached the gate: $refined_rate"
  touch results/phase71_arrange_ready_for_full7.complete
else
  echo "Arrange remains below the gate after train-only gripper refinement: $refined_rate" >&2
fi

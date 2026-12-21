#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v4_7tasks.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
OUT=results/phase72_eiwam_full_arx5_selection
ARRANGE_PIPELINE_PID="$(cat /tmp/eiwam_phase71_arrange_pipeline.pid)"
TASKS=(turn_on_the_light_switch hang_the_cup press_the_button wipe_the_table water_the_flowers pick_out_the_green_blocks arrange_flowers)

while [[ ! -e results/phase71_arrange_ready_for_full7.complete ]]; do
  if [[ ! -e results/phase71_eiwam_arrange_expert_sweep.complete ]]; then
    stat="$(ps -o stat= -p "$ARRANGE_PIPELINE_PID" 2>/dev/null || true)"
    if [[ -z "$stat" || "${stat:0:1}" == Z ]]; then
      echo "Arrange pipeline ended without a completion marker" >&2
      exit 1
    fi
  fi
  sleep 20
done

env PYTHONPATH=src "$PYTHON" scripts/select_eiwam_full_arx5_experts.py \
  --output-dir "$OUT"

env PYTHONPATH=src "$PYTHON" - <<'PY'
import json
import subprocess
import sys
from pathlib import Path

root = Path("results/phase72_eiwam_full_arx5_selection")
raw = json.loads((root / "raw_task_adapter_map.json").read_text())
final = {}
for task, source in raw.items():
    output = root / "adapters" / f"{task}.pt"
    subprocess.run(
        [
            sys.executable,
            "scripts/expand_eiwam_adapter_task_vocabulary.py",
            "--input",
            source,
            "--target-manifest",
            "manifests/robochallenge_arx5_eiwam_v4_7tasks.json",
            "--output",
            str(output),
        ],
        check=True,
    )
    final[task] = str(output)
(root / "task_adapter_map.json").write_text(json.dumps(final, indent=2) + "\n")
calibrations = json.loads((root / "raw_task_gripper_calibration_map.json").read_text())
(root / "task_gripper_calibration_map.json").write_text(
    json.dumps(calibrations, indent=2) + "\n"
)
PY

mkdir -p "$OUT/strict_full7"
pids=()
for task in "${TASKS[@]}"; do
  adapter="$($PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$OUT/task_adapter_map.json" "$task")"
  calibration="$($PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]) or "")' "$OUT/task_gripper_calibration_map.json" "$task")"
  calibration_args=()
  if [[ -n "$calibration" ]]; then
    calibration_args+=(--gripper-calibration "$calibration")
  fi
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --adapter-checkpoint "$adapter" --feature-cache-root "$CACHE" \
    --split val --tasks "$task" --anchor-weights 1.0 \
    --state-mode calibrated-derived --batch-size 128 --workers 0 \
    --max-windows 4096 --primary-only \
    --joint-thresholds 0.03 0.05 0.08 0.10 \
    --gripper-thresholds 0.0005 0.001 0.002 \
    "${calibration_args[@]}" \
    --output "$OUT/strict_full7/${task}.json" \
    > "/tmp/eiwam_phase72_eval_${task}.log" 2>&1 &
  pids+=("$!")
  if [[ "${#pids[@]}" -eq 4 ]]; then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
done
for pid in "${pids[@]}"; do wait "$pid"; done

"$PYTHON" - <<'PY'
import json
from pathlib import Path

root = Path("results/phase72_eiwam_full_arx5_selection")
tasks = [
    "turn_on_the_light_switch",
    "hang_the_cup",
    "press_the_button",
    "wipe_the_table",
    "water_the_flowers",
    "pick_out_the_green_blocks",
    "arrange_flowers",
]
keys = [
    "joint_0.08_gripper_0.002",
    "joint_0.08_gripper_0.001",
    "joint_0.05_gripper_0.0005",
]
rows = {}
for task in tasks:
    result = json.loads((root / "strict_full7" / f"{task}.json").read_text())["results"]["1.0"]
    proxy = result["offline_replay_proxy_by_task"][task]
    rows[task] = {
        key: {
            "episode_pass": proxy[key]["episode_95pct_first_step_pass_rate"],
            "window_pass": proxy[key]["first_step_window_pass_rate"],
        }
        for key in keys
    }
report = {
    "schema": "sparseroute-wam.ei-arx5-full7-offline-report.v1",
    "tasks": rows,
    "macro": {
        key: {
            metric: sum(rows[t][key][metric] for t in tasks) / len(tasks)
            for metric in ("episode_pass", "window_pass")
        }
        for key in keys
    },
}
(root / "strict_full7_report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
PY

touch "$OUT/full7_finalize.complete"

#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
SWEEP_MODE=${EIWAM_SWEEP_MODE:-fast}
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
LIGHT=results/phase53_eiwam_light_full_firststep_s3000
TASKS=(turn_on_the_light_switch hang_the_cup press_the_button wipe_the_table)

if [[ "$SWEEP_MODE" == full ]]; then
  MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
  CANONICAL=results/phase54_eiwam_arx5_all_tasks_firststep_s6000
  SELECTION=results/phase54_eiwam_arx5_full_sweep_selection
  STRICT_MAX_WINDOWS=4096
  SWEEP_PARALLELISM=${EIWAM_SWEEP_PARALLELISM:-5}
  SWEEP_START_INDEX=0
  SELECTION_SCHEMA=sparseroute-wam.ei-arx5-full-sweep-selection.v1
  NAMES=(canonical lr1e4_fs8 lr2e4_fs6 lr5e5_fs8 hardfocus_lr1e4_fs8 from_light_lr1e4_fs8)
  DIRS=(
    results/phase54_eiwam_arx5_all_tasks_firststep_s6000
    results/phase54_eiwam_arx5_all_tasks_lr1e4_fs8_s6000
    results/phase54_eiwam_arx5_all_tasks_lr2e4_fs6_s6000
    results/phase54_eiwam_arx5_all_tasks_lr5e5_fs8_s6000
    results/phase54_eiwam_arx5_all_tasks_hardfocus_lr1e4_fs8_s6000
    results/phase54_eiwam_arx5_all_tasks_from_light_lr1e4_fs8_s6000
  )
elif [[ "$SWEEP_MODE" == fast ]]; then
  MANIFEST=manifests/robochallenge_arx5_eiwam_fastlane_v1.json
  CANONICAL=results/phase54_eiwam_arx5_fastlane_firststep_s4000
  SELECTION=results/phase54_eiwam_arx5_fastlane_sweep_selection
  STRICT_MAX_WINDOWS=6144
  SWEEP_PARALLELISM=${EIWAM_SWEEP_PARALLELISM:-1}
  SWEEP_START_INDEX=1
  SELECTION_SCHEMA=sparseroute-wam.ei-arx5-fastlane-sweep-selection.v1
  NAMES=(canonical lr3e4_fs4 lr5e5_fs4 lr1e4_fs8 lr2e4_fs6)
  DIRS=(
    results/phase54_eiwam_arx5_fastlane_firststep_s4000
    results/phase54_eiwam_arx5_fastlane_lr3e4_fs4_s4000
    results/phase54_eiwam_arx5_fastlane_lr5e5_fs4_s4000
    results/phase54_eiwam_arx5_fastlane_lr1e4_fs8_s4000
    results/phase54_eiwam_arx5_fastlane_lr2e4_fs6_s4000
  )
else
  echo "unsupported EI-WAM sweep mode: $SWEEP_MODE" >&2
  exit 2
fi

# Canonical post-evaluation first selects among best/best-first/latest.  The
# other sweep members expose their independently tracked best-first checkpoint.
while [[ ! -f "${DIRS[0]}/strict_selection.json" || \
         ! -f "${DIRS[0]}/adapter_selected.pt" ]]; do
  sleep 30
done
for index in $(seq 1 $((${#NAMES[@]} - 1))); do
  while [[ ! -f "${DIRS[$index]}/summary.json" || \
           ! -f "${DIRS[$index]}/adapter_best_firststep.pt" ]]; do
    sleep 30
  done
done

mkdir -p "$SELECTION"
COMMON=(
  --manifest "$MANIFEST" --base-checkpoint "$BASE"
  --feature-cache-root "$CACHE" --split val --tasks "${TASKS[@]}"
  --anchor-weights 1.0 --state-mode calibrated-derived
  --batch-size 128 --workers 0 --max-windows "$STRICT_MAX_WINDOWS"
  --primary-only
  --joint-thresholds 0.03 0.05 0.08 0.10
  --gripper-thresholds 0.0005 0.001 0.002
)

env SELECTION_DIR="$SELECTION" CANONICAL_DIR="$CANONICAL" \
  SELECTION_SCHEMA="$SELECTION_SCHEMA" SWEEP_MODE="$SWEEP_MODE" "$PYTHON" - <<'PY'
import json
import shutil
from pathlib import Path
import os

selection_dir = Path(os.environ["SELECTION_DIR"])
canonical_dir = Path(os.environ["CANONICAL_DIR"])
selection = json.loads((canonical_dir / "strict_selection.json").read_text())
sources = {
    "fast_best": canonical_dir / "strict_val_best.json",
    "fast_best_firststep": canonical_dir / "strict_val.json",
    "fast_latest": canonical_dir / "strict_val_latest.json",
}
if os.environ["SWEEP_MODE"] == "fast":
    shutil.copy2(
        sources[selection["selected"]],
        selection_dir / "strict_val_canonical.json",
    )
shutil.copy2(
    canonical_dir / "strict_val_light_reference.json",
    selection_dir / "strict_val_light_reference.json",
)
PY

pids=()
wait_batch() {
  local batch_status=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      batch_status=1
    fi
  done
  pids=()
  return "$batch_status"
}
status=0
for index in $(seq "$SWEEP_START_INDEX" $((${#NAMES[@]} - 1))); do
  name="${NAMES[$index]}"
  directory="${DIRS[$index]}"
  checkpoint="$directory/adapter_best_firststep.pt"
  if [[ "$index" == 0 ]]; then
    checkpoint="$directory/adapter_selected.pt"
  fi
  if [[ -s "$SELECTION/strict_val_${name}.json" ]]; then
    continue
  fi
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
    scripts/evaluate_eiwam_arx5.py "${COMMON[@]}" \
    --adapter-checkpoint "$checkpoint" \
    --output "$SELECTION/strict_val_${name}.json" \
    > "/tmp/eiwam_sweep_${name}_eval.log" 2>&1 &
  pids+=("$!")
  if ((${#pids[@]} >= SWEEP_PARALLELISM)); then
    wait_batch || status=1
  fi
done

if ((${#pids[@]})); then
  wait_batch || status=1
fi
if [[ "$status" != 0 ]]; then
  echo "one or more sweep evaluations failed" >&2
  exit "$status"
fi

env SELECTION_DIR="$SELECTION" CANONICAL_DIR="$CANONICAL" \
  SELECTION_SCHEMA="$SELECTION_SCHEMA" SWEEP_NAMES="${NAMES[*]}" \
  SWEEP_DIRS="${DIRS[*]}" "$PYTHON" - <<'PY'
import json
import os
import shutil
from pathlib import Path

selection_dir = Path(os.environ["SELECTION_DIR"])
canonical_dir = Path(os.environ["CANONICAL_DIR"])
tasks = (
    "turn_on_the_light_switch",
    "hang_the_cup",
    "press_the_button",
    "wipe_the_table",
)
names = os.environ["SWEEP_NAMES"].split()
directories = [Path(value) for value in os.environ["SWEEP_DIRS"].split()]
if len(names) != len(directories):
    raise RuntimeError("sweep names/directories mismatch")
specs = {
    name: (
        directory / ("adapter_selected.pt" if index == 0 else "adapter_best_firststep.pt"),
        directory / "summary.json",
    )
    for index, (name, directory) in enumerate(zip(names, directories))
}
reference = json.loads(
    (selection_dir / "strict_val_light_reference.json").read_text()
)
reference_first = reference["results"]["1.0"]["overall"][
    "normalized_first_joint_mae"
]

def metrics(name):
    payload = json.loads((selection_dir / f"strict_val_{name}.json").read_text())
    route = payload["results"]["1.0"]
    by_task = route["by_task"]
    missing = [task for task in tasks if task not in by_task]
    if missing:
        raise RuntimeError(f"{name} evaluation missing tasks: {missing}")
    task_metrics = {
        task: {
            "normalized_action_mae": by_task[task]["normalized_action_mae"],
            "normalized_first_joint_mae": by_task[task][
                "normalized_first_joint_mae"
            ],
            "native_joint_mae": by_task[task]["native_joint_mae"],
            "samples": by_task[task]["samples"],
        }
        for task in tasks
    }
    proxy_key = "joint_0.08_gripper_0.001"
    task_proxy = route["offline_replay_proxy_by_task"]
    task_episode_rates = {
        task: task_proxy[task][proxy_key]["episode_95pct_first_step_pass_rate"]
        for task in tasks
    }
    return {
        "macro_normalized_first_joint_mae": sum(
            task_metrics[task]["normalized_first_joint_mae"] for task in tasks
        ) / len(tasks),
        "overall_normalized_first_joint_mae": route["overall"][
            "normalized_first_joint_mae"
        ],
        "overall_normalized_action_mae": route["overall"][
            "normalized_action_mae"
        ],
        "overall_native_joint_mae": route["overall"]["native_joint_mae"],
        "light_first_joint_mae": task_metrics["turn_on_the_light_switch"][
            "normalized_first_joint_mae"
        ],
        "macro_episode_95pct_first_step_pass_rate_0.08": sum(
            task_episode_rates.values()
        ) / len(tasks),
        "minimum_task_episode_95pct_first_step_pass_rate_0.08": min(
            task_episode_rates.values()
        ),
        "episode_95pct_first_step_pass_rate_0.08_by_task": task_episode_rates,
        "by_task": task_metrics,
        "windows": payload["windows"],
        "cached_episodes": payload["cached_episodes"],
    }

candidates = {}
for name, (checkpoint, summary_path) in specs.items():
    summary = json.loads(summary_path.read_text())
    candidates[name] = {
        "checkpoint": checkpoint,
        "base_fingerprint_unchanged": bool(
            summary.get("base_fingerprint_unchanged")
        ),
        "metrics": metrics(name),
    }

light_tolerance = 0.05
eligible = {
    name: value
    for name, value in candidates.items()
    if value["base_fingerprint_unchanged"]
    and value["metrics"]["light_first_joint_mae"]
    <= reference_first * (1.0 + light_tolerance)
}
constraint_satisfied = bool(eligible)
pool = eligible if eligible else candidates
target_episode_rate = 0.92
success_eligible = {
    name: value
    for name, value in pool.items()
    if value["metrics"]["macro_episode_95pct_first_step_pass_rate_0.08"]
    >= target_episode_rate
}
rank_pool = success_eligible if success_eligible else pool
selected_name = min(
    rank_pool,
    key=lambda name: (
        -rank_pool[name]["metrics"]["macro_episode_95pct_first_step_pass_rate_0.08"],
        -rank_pool[name]["metrics"]["minimum_task_episode_95pct_first_step_pass_rate_0.08"],
        rank_pool[name]["metrics"]["macro_normalized_first_joint_mae"],
        rank_pool[name]["metrics"]["overall_native_joint_mae"],
    ),
)
source = candidates[selected_name]["checkpoint"]
selected = selection_dir / "adapter_selected.pt"
shutil.copy2(source, selected)

# The already-running canonical pipeline reads this filename only after the
# complete cache finishes. Preserve its prior contents, then atomically route
# it to the global sweep winner.
pipeline_initializer = canonical_dir / "adapter_best_firststep.pt"
backup = canonical_dir / "adapter_best_firststep_before_sweep_selection.pt"
if not backup.exists():
    shutil.copy2(pipeline_initializer, backup)
temporary = canonical_dir / "adapter_best_firststep.sweep_selected.tmp"
shutil.copy2(source, temporary)
os.replace(temporary, pipeline_initializer)

selection = {
    "schema": os.environ["SELECTION_SCHEMA"],
    "primary_metric": "macro_normalized_first_joint_mae",
    "light_reference_normalized_first_joint_mae": reference_first,
    "light_non_regression_tolerance": light_tolerance,
    "light_constraint_satisfied": constraint_satisfied,
    "offline_episode_proxy_target": target_episode_rate,
    "success_target_satisfied": bool(success_eligible),
    "eligible_candidates": sorted(eligible),
    "candidates": {
        name: {
            "checkpoint": str(value["checkpoint"].resolve()),
            "base_fingerprint_unchanged": value[
                "base_fingerprint_unchanged"
            ],
            **value["metrics"],
        }
        for name, value in candidates.items()
    },
    "selected": selected_name,
    "selected_source": str(source.resolve()),
    "selected_checkpoint": str(selected.resolve()),
    "pipeline_initializer": str(pipeline_initializer.resolve()),
    "selected_metrics": candidates[selected_name]["metrics"],
}
(selection_dir / "strict_selection.json").write_text(
    json.dumps(selection, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(selection, indent=2))
PY

if [[ "$SWEEP_MODE" == full ]]; then
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
    scripts/evaluate_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --adapter-checkpoint "$SELECTION/adapter_selected.pt" \
    --feature-cache-root "$CACHE" --split val --tasks "${TASKS[@]}" \
    --anchor-weights 1.0 --state-mode calibrated-derived \
    --batch-size 128 --workers 0 --max-windows 8192 --primary-only \
    --joint-thresholds 0.03 0.05 0.08 0.10 \
    --gripper-thresholds 0.0005 0.001 0.002 \
    --output "$SELECTION/strict_val_selected_8192.json" \
    > /tmp/eiwam_full_sweep_selected_8192_eval.log 2>&1
fi

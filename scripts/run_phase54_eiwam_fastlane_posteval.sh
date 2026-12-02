#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=${EIWAM_MANIFEST:-manifests/robochallenge_arx5_eiwam_fastlane_v1.json}
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
FAST=${EIWAM_RESULT_DIR:-results/phase54_eiwam_arx5_fastlane_firststep_s4000}
LIGHT=results/phase53_eiwam_light_full_firststep_s3000
STRICT_MAX_WINDOWS=${EIWAM_STRICT_MAX_WINDOWS:-6144}
SELECTION_SCHEMA=${EIWAM_SELECTION_SCHEMA:-sparseroute-wam.ei-arx5-fastlane-strict-selection.v1}
TASKS=(turn_on_the_light_switch hang_the_cup press_the_button wipe_the_table)

# The main pipeline writes strict_val.json only after training and its own
# best-first-step evaluation have both completed.  Waiting for it prevents two
# strict evaluators from competing for the GPU.
while [[ ! -f "$FAST/summary.json" || ! -f "$FAST/strict_val.json" || \
         ! -f "$FAST/adapter_best.pt" || ! -f "$FAST/adapter_best_firststep.pt" || \
         ! -f "$FAST/adapter_latest.pt" ]]; do
  sleep 30
done

COMMON=(
  --manifest "$MANIFEST" --base-checkpoint "$BASE"
  --feature-cache-root "$CACHE" --split val --tasks "${TASKS[@]}"
  --anchor-weights 1.0 --state-mode calibrated-derived
  --batch-size 64 --workers 0 --max-windows "$STRICT_MAX_WINDOWS"
  --joint-thresholds 0.03 0.05 0.08 0.10
  --gripper-thresholds 0.0005 0.001 0.002
)

pids=()
env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
  "${COMMON[@]}" --adapter-checkpoint "$FAST/adapter_best.pt" \
  --output "$FAST/strict_val_best.json" > /tmp/eiwam_fastlane_best_eval.log 2>&1 &
pids+=("$!")

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
  "${COMMON[@]}" --adapter-checkpoint "$FAST/adapter_latest.pt" \
  --output "$FAST/strict_val_latest.json" > /tmp/eiwam_fastlane_latest_eval.log 2>&1 &
pids+=("$!")

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
  --manifest "$MANIFEST" --base-checkpoint "$BASE" \
  --adapter-checkpoint "$LIGHT/adapter_selected.pt" \
  --feature-cache-root "$CACHE" --split val --tasks turn_on_the_light_switch \
  --anchor-weights 1.0 --state-mode calibrated-derived \
  --batch-size 64 --workers 0 --max-windows 4096 \
  --joint-thresholds 0.03 0.05 0.08 0.10 \
  --gripper-thresholds 0.0005 0.001 0.002 \
  --output "$FAST/strict_val_light_reference.json" \
  > /tmp/eiwam_fastlane_light_reference_eval.log 2>&1 &
pids+=("$!")

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
if [[ "$status" != 0 ]]; then
  echo "one or more strict evaluations failed" >&2
  exit "$status"
fi

env FAST_DIR="$FAST" SELECTION_SCHEMA="$SELECTION_SCHEMA" "$PYTHON" - <<'PY'
import json
import os
import shutil
from pathlib import Path

fast = Path(os.environ["FAST_DIR"])
tasks = (
    "turn_on_the_light_switch",
    "hang_the_cup",
    "press_the_button",
    "wipe_the_table",
)
summary = json.loads((fast / "summary.json").read_text())
reference = json.loads((fast / "strict_val_light_reference.json").read_text())
reference_first = reference["results"]["1.0"]["overall"][
    "normalized_first_joint_mae"
]

def metrics(path):
    payload = json.loads(path.read_text())
    route = payload["results"]["1.0"]
    by_task = route["by_task"]
    missing = [task for task in tasks if task not in by_task]
    if missing:
        raise RuntimeError(f"strict evaluation missing tasks: {missing}")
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

candidates = {
    "fast_best": (fast / "adapter_best.pt", metrics(fast / "strict_val_best.json")),
    "fast_best_firststep": (
        fast / "adapter_best_firststep.pt",
        metrics(fast / "strict_val.json"),
    ),
    "fast_latest": (
        fast / "adapter_latest.pt",
        metrics(fast / "strict_val_latest.json"),
    ),
}
light_tolerance = 0.05
fingerprint_ok = bool(summary.get("base_fingerprint_unchanged"))
eligible = {
    name: value
    for name, value in candidates.items()
    if fingerprint_ok
    and value[1]["light_first_joint_mae"]
    <= reference_first * (1.0 + light_tolerance)
}
constraint_satisfied = bool(eligible)
pool = eligible if eligible else candidates
target_episode_rate = 0.92
success_eligible = {
    name: value
    for name, value in pool.items()
    if value[1]["macro_episode_95pct_first_step_pass_rate_0.08"]
    >= target_episode_rate
}
rank_pool = success_eligible if success_eligible else pool
selected_name = min(
    rank_pool,
    key=lambda name: (
        -rank_pool[name][1]["macro_episode_95pct_first_step_pass_rate_0.08"],
        -rank_pool[name][1]["minimum_task_episode_95pct_first_step_pass_rate_0.08"],
        rank_pool[name][1]["macro_normalized_first_joint_mae"],
        rank_pool[name][1]["overall_native_joint_mae"],
    ),
)
source, selected_metrics = candidates[selected_name]
selected = fast / "adapter_selected.pt"
shutil.copy2(source, selected)

# The already-running phase-54 pipeline names adapter_best_firststep.pt as the
# full-corpus initializer.  Preserve the original and atomically route that
# filename to the fair-selection winner before full caching can finish.
pipeline_initializer = fast / "adapter_best_firststep.pt"
rerouted = source.resolve() != pipeline_initializer.resolve()
if rerouted:
    original = fast / "adapter_best_firststep_before_strict_selection.pt"
    if not original.exists():
        shutil.copy2(pipeline_initializer, original)
    temporary = fast / "adapter_best_firststep.selected.tmp"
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
    "base_fingerprint_unchanged": fingerprint_ok,
    "eligible_candidates": sorted(eligible),
    "candidates": {name: value[1] for name, value in candidates.items()},
    "selected": selected_name,
    "selected_source": str(source.resolve()),
    "selected_checkpoint": str(selected.resolve()),
    "pipeline_initializer_rerouted": rerouted,
    "selected_metrics": selected_metrics,
}
(fast / "strict_selection.json").write_text(
    json.dumps(selection, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(selection, indent=2))
PY

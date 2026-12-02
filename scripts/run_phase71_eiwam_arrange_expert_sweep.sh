#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST=manifests/robochallenge_arx5_eiwam_v4_7tasks.json
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
INITIAL=results/phase54_eiwam_arx5_full_sweep_selection/adapter_selected.pt
CACHE=data/robochallenge_arx5_phase52_visual_cache
TASK=arrange_flowers
VARIANTS=(lr1e4_native16 lr5e5_native8_g8 lr2e5_native16_p04x4_g16)

expected_episodes="$($PYTHON - <<'PY'
import json
d = json.load(open("manifests/robochallenge_arx5_eiwam_v4_7tasks.json"))
print(sum(1 for row in d["episodes"] if row["task"] == "arrange_flowers"))
PY
)"
cached_episodes="$(
  find "$CACHE/$TASK" -regextype posix-extended -type f \
    -regex '.*/episode_[0-9]{6}\.npy' | wc -l
)"
if [[ "$cached_episodes" -ne "$expected_episodes" ]]; then
  echo "Arrange cache incomplete: $cached_episodes/$expected_episodes" >&2
  exit 1
fi

pids=()
for variant in "${VARIANTS[@]}"; do
  extra=()
  case "$variant" in
    lr1e4_native16)
      lr=1e-4; native_weight=16.0; gripper_weight=0.0; seed=20260951
      ;;
    lr5e5_native8_g8)
      lr=5e-5; native_weight=8.0; gripper_weight=8.0; seed=20260952
      ;;
    lr2e5_native16_p04x4_g16)
      lr=2e-5; native_weight=16.0; gripper_weight=16.0; seed=20260953
      extra+=(--phase-sampling-multiplier 0=4.0)
      extra+=(--phase-sampling-multiplier 4=4.0)
      ;;
  esac
  output="results/phase71_eiwam_arrange_${variant}_s2500"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/train_eiwam_arx5.py \
    --manifest "$MANIFEST" --base-checkpoint "$BASE" \
    --initial-adapter-checkpoint "$INITIAL" --allow-task-vocabulary-expansion \
    --output-dir "$output" --feature-cache-root "$CACHE" \
    --available-cache-only --train-tasks "$TASK" \
    --state-mode calibrated-derived --sampling-mode task-robot-balanced \
    --steps 2500 --batch-size 64 --workers 0 --cpu-threads 2 \
    --learning-rate "$lr" --eval-every 500 --val-batches 16 \
    --max-val-windows 1024 --flow-steps 12 --anchor-weight 1.0 \
    --flow-loss-weight 0.25 --anchor-loss-weight 2.0 \
    --first-step-loss-weight 4.0 \
    --native-first-step-loss-weight "$native_weight" \
    --first-gripper-loss-weight "$gripper_weight" --seed "$seed" \
    "${extra[@]}" \
    > "/tmp/eiwam_phase71_train_${variant}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
[[ "$status" -eq 0 ]]

pids=()
for variant in "${VARIANTS[@]}"; do
  output="results/phase71_eiwam_arrange_${variant}_s2500"
  for checkpoint in adapter_best_firststep adapter_latest; do
    env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_eiwam_arx5.py \
      --manifest "$MANIFEST" --base-checkpoint "$BASE" \
      --adapter-checkpoint "$output/${checkpoint}.pt" \
      --feature-cache-root "$CACHE" --split val --tasks "$TASK" \
      --anchor-weights 1.0 --state-mode calibrated-derived \
      --batch-size 128 --workers 0 --max-windows 4096 --primary-only \
      --joint-thresholds 0.03 0.05 0.08 0.10 \
      --gripper-thresholds 0.0005 0.001 0.002 \
      --output "$output/strict_val_${checkpoint}_4096.json" \
      > "/tmp/eiwam_phase71_eval_${variant}_${checkpoint}.log" 2>&1 &
    pids+=("$!")
  done
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
[[ "$status" -eq 0 ]]
touch results/phase71_eiwam_arrange_expert_sweep.complete

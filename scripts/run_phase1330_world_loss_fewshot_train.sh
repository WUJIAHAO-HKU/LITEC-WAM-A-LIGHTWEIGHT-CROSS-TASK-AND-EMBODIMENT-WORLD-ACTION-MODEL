#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language_fewshot5.json"
export PYTHONPATH="$ROOT/src"

run_one() {
  local variant="$1" seed="$2"
  local out="$ROOT/results/phase1330_fewshot5_${variant}_h776_seed${seed}"
  if test -s "$out/model_final.pt"; then echo "skip $variant $seed"; return; fi
  mkdir -p "$out"
  local extra=()
  if [[ "$variant" == world_joint ]]; then
    extra=(--mode joint --router-supervision-weight 0.02 --phase-class-weighting inverse_sqrt)
  else
    extra=(--mode action_only)
  fi
  CUDA_VISIBLE_DEVICES=0 "$PY" "$ROOT/scripts/train_libero_short.py" \
    --manifest "$MANIFEST" --output-dir "$out" --steps 3000 --batch-size 8 --workers 1 \
    --hidden 776 --experts 8 --top-k 2 --capacity-factor 3.0 \
    --learning-rate 1e-4 --warmup-steps 120 --min-lr-ratio 0.1 --seed "$seed" \
    --language-mode tokens --use-wrist --memory-cap-gib 50 "${extra[@]}" \
    >"$out/train.log" 2>&1
}

pids=()
for seed in 20260829 20260830 20260831 20260832 20260833 20260834; do
  run_one world_joint "$seed" & pids+=("$!")
  run_one action_only "$seed" & pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
exit "$failed"

#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language_fewshot5.json"
export PYTHONPATH="$ROOT/src"

common=(--manifest "$MANIFEST" --batch-size 8 --workers 1 --hidden 776 --experts 8 --top-k 2
        --capacity-factor 3.0 --learning-rate 1e-4 --min-lr-ratio 0.1
        --language-mode tokens --use-wrist --memory-cap-gib 50)

pretrain() {
  local seed="$1" out="$ROOT/results/phase1340_fewshot5_world_pretrain_h776_seed${seed}"
  test -s "$out/model_final.pt" && return
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES=0 "$PY" "$ROOT/scripts/train_libero_short.py" "${common[@]}" \
    --output-dir "$out" --steps 2000 --warmup-steps 80 --seed "$seed" --mode world_only \
    --router-supervision-weight 0.02 --phase-class-weighting inverse_sqrt >"$out/train.log" 2>&1
}

finetune() {
  local seed="$1"
  local init="$ROOT/results/phase1340_fewshot5_world_pretrain_h776_seed${seed}/model_final.pt"
  local out="$ROOT/results/phase1340_fewshot5_world_pretrained_action_h776_seed${seed}"
  test -s "$out/model_final.pt" && return
  test -s "$init"
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES=0 "$PY" "$ROOT/scripts/train_libero_short.py" "${common[@]}" \
    --output-dir "$out" --init-checkpoint "$init" --steps 3000 --warmup-steps 120 \
    --seed "$seed" --mode action_only >"$out/train.log" 2>&1
}

pids=()
for seed in 20260829 20260830 20260831 20260832 20260833 20260834; do pretrain "$seed" & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
pids=()
for seed in 20260829 20260830 20260831 20260832 20260833 20260834; do finetune "$seed" & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done

"$PY" - <<'PY'
import json
from pathlib import Path
root=Path("/root/blockdata/SparseRoute-WAM-Paper/results")
rows=[]
for seed in range(20260829,20260835):
    values={}
    for name,path in {
        "world_pretrained":root/f"phase1340_fewshot5_world_pretrained_action_h776_seed{seed}"/"train.log",
        "scratch":root/f"phase1330_fewshot5_action_only_h776_seed{seed}"/"train.log",
    }.items():
        values[name]=json.loads(path.read_text())["validation_after"]["action"]
    rows.append({"seed":seed,**values,"delta":values["world_pretrained"]-values["scratch"]})
out={"schema":"sparseroute-wam.phase1340-world-pretrain-openloop.v1","metric":"held-out action flow matching loss (lower is better)","rows":rows,"mean_world_pretrained":sum(r["world_pretrained"] for r in rows)/len(rows),"mean_scratch":sum(r["scratch"] for r in rows)/len(rows)}
(root/"phase1340_world_pretrain_openloop_summary.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
PY

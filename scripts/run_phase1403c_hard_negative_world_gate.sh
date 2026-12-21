#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
OUTROOT=/root/blockdata1/eiwam_paper_ablation
OUT="$OUTROOT/phase1403c_hard_negative_world_gate"
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

run_variant() {
  local name=$1 port=$2 adapter=${3:-}
  local out="$OUT/$name"; mkdir -p "$out"
  local world_args=()
  if [[ -n "$adapter" ]]; then world_args+=(--world-innovation-checkpoint "$adapter" --world-innovation-mode latent); fi
  "$SPY" "$ROOT/scripts/serve_sparse_wam_libero_phase37.py" \
    --checkpoint "$BASE" --manifest "$MANIFEST" \
    --phase-plan-map "$ROOT/manifests/phase39_book_phase_plan.json" \
    --action-samples-overrides "$ROOT/manifests/phase43_action_samples_overrides.json" \
    --gripper-inference-mode flow --minimum-open-calls 4 \
    --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
    --dynamics-top-k-override 2 --memory-cap-gib 14 \
    "${world_args[@]}" --host 127.0.0.1 --port "$port" >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
  trap cleanup EXIT
  for _ in $(seq 1 120); do
    grep -q '"ready": true' "$out/server.log" 2>/dev/null && break
    kill -0 "$server_pid" 2>/dev/null || { cat "$out/server.log" >&2; return 1; }
    sleep 1
  done
  grep -q '"ready": true' "$out/server.log"
  "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial --task-ids 0 --num-trials 4 \
    --initial-state-indices 13 18 26 27 --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$port" --video-limit 0 --no-trace \
    --policy-seed 0 --policy-request-timeout 180 \
    --results-json "$out/spatial0.json" --run-name "phase1403c-${name}-spatial0" \
    >"$out/spatial0.log" 2>&1
  cleanup; trap - EXIT; touch "$out/complete"
}

pids=()
run_variant baseline 18950 "" & pids+=("$!")
run_variant d0025 18951 "$OUTROOT/phase1403_direct_world_d0025/adapter_final.pt" & pids+=("$!")
run_variant d0050 18952 "$OUTROOT/phase1403_direct_world_d0050/adapter_final.pt" & pids+=("$!")
run_variant d0100 18953 "$OUTROOT/phase1403_direct_world_d0100/adapter_final.pt" & pids+=("$!")
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
[[ "$failed" -eq 0 ]]

python3 - "$OUT" "$OUTROOT" <<'PY'
import json,shutil,sys
root,outroot=sys.argv[1:]
rows={}
for tag in ('baseline','d0025','d0050','d0100'):
    x=json.load(open(f'{root}/{tag}/spatial0.json'))
    task=x['libero_spatial']['tasks'][0]
    rows[tag]={'successes':int(task['successes']),'trials':int(task['trials']),'rate':task['success_rate'],'language':task['language']}
for tag in ('d0025','d0050','d0100'):
    result=json.load(open(f'{outroot}/phase1403_direct_world_{tag}/result.json'))
    rows[tag]['heldout_world_mse']=result['metrics']['world_mse']
# Closed-loop success is primary.  When it ties, prefer the smallest residual
# bound to minimize distribution shift from the 96% frozen policy.
delta_order={'d0025':0.025,'d0050':0.050,'d0100':0.100}
ranked=sorted(('d0025','d0050','d0100'),key=lambda k:(-rows[k]['successes'],delta_order[k]))
selected=ranked[0] if rows[ranked[0]]['successes']>rows['baseline']['successes'] else 'baseline'
payload={'schema':'ei-wam.phase1403c-hard-negative-world-selection.v1','selection_task':'LIBERO-Spatial task0','hard_negative_states':[13,18,26,27],'final_states_sealed':list(range(10)),'rows':rows,'selected':selected}
if selected!='baseline':
    dst=f'{outroot}/phase1403_selected_direct_world_adapter.pt'
    shutil.copy2(f'{outroot}/phase1403_direct_world_{selected}/adapter_final.pt',dst)
    route=f'{outroot}/phase1403_selected_world_instructions.json'
    json.dump([rows[selected]['language']],open(route,'w'),indent=2)
    payload.update(selected_adapter=dst,selected_instruction_routes=route)
else: payload.update(selected_adapter=None,selected_instruction_routes=None)
json.dump(payload,open(root+'/selection.json','w'),indent=2)
print(json.dumps(payload,indent=2))
PY
touch "$OUTROOT/phase1403c_hard_negative_selection.complete"

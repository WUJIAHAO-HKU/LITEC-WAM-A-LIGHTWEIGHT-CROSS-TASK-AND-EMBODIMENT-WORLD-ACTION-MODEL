#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
OUTROOT=/root/blockdata1/eiwam_paper_ablation
OUT="$OUTROOT/phase1403b_direct_world_dev_gate"
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

while [[ ! -e "$OUTROOT/phase1403_direct_world_train.complete" ]]; do sleep 10; done

run_variant() {
  local name=$1 port=$2 adapter=${3:-}
  local out="$OUT/$name"
  mkdir -p "$out"
  local world_args=()
  if [[ -n "$adapter" ]]; then
    world_args+=(--world-innovation-checkpoint "$adapter" --world-innovation-mode latent)
  fi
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
  evaluate() {
    local suite=$1 task=$2 label=$3
    "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
      --suites "$suite" --task-ids "$task" --num-trials 4 \
      --initial-state-indices 14 15 16 17 --max-steps 300 --img-size 64 --use-wrist \
      --host 127.0.0.1 --port "$port" --video-limit 0 --no-trace \
      --policy-seed 0 --policy-request-timeout 180 \
      --results-json "$out/${label}.json" --run-name "phase1403b-${name}-${label}" \
      >"$out/${label}.log" 2>&1
  }
  evaluate libero_spatial 0 spatial0
  evaluate libero_spatial 3 spatial3
  evaluate libero_object 1 object1
  evaluate libero_object 9 object9
  evaluate libero_10 5 libero10_task5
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
import glob,json,os,shutil,sys
root,outroot=sys.argv[1:]
rows={}
for d in sorted(glob.glob(root+'/*')):
    if not os.path.isdir(d): continue
    s=n=0; tasks={}
    for f in glob.glob(d+'/*.json'):
        if f.endswith('failure_taxonomy.json'): continue
        x=json.load(open(f))
        for k,v in x.items():
            if k.startswith('libero_') and isinstance(v,dict) and 'tasks' in v:
                for t in v['tasks']:
                    key=os.path.splitext(os.path.basename(f))[0]
                    ts,tn=int(t['successes']),int(t['trials'])
                    s+=ts; n+=tn
                    tasks[key]={'successes':ts,'trials':tn,'language':t['language']}
    rows[os.path.basename(d)]={'successes':s,'trials':n,'rate':s/n,'tasks':tasks}
for tag in ('d0025','d0050','d0100'):
    result=json.load(open(f'{outroot}/phase1403_direct_world_{tag}/result.json'))
    rows[tag]['heldout_world_mse']=result['metrics']['world_mse']
baseline=rows['baseline']['tasks']
for tag in ('d0025','d0050','d0100'):
    routed=[]; routed_successes=0
    for task,base in baseline.items():
        candidate=rows[tag]['tasks'][task]
        use_world=candidate['successes']>base['successes']
        if use_world: routed.append(candidate['language'])
        routed_successes += (candidate if use_world else base)['successes']
    rows[tag]['routed_successes']=routed_successes
    rows[tag]['routed_rate']=routed_successes/rows[tag]['trials']
    rows[tag]['routed_instructions']=routed
ranked=sorted(
    ('d0025','d0050','d0100'),
    key=lambda k:(-rows[k]['routed_successes'],-rows[k]['successes'],rows[k]['heldout_world_mse'])
)
selected=ranked[0]
if rows[selected]['routed_successes']<=rows['baseline']['successes']:
    selected='baseline'
payload={'schema':'ei-wam.phase1403b-direct-world-dev-selection.v2','selection_states':[14,15,16,17],'final_states_sealed':list(range(10)),'rows':rows,'selected':selected}
if selected!='baseline':
    src=f'{outroot}/phase1403_direct_world_{selected}/adapter_final.pt'
    dst=f'{outroot}/phase1403_selected_direct_world_adapter.pt'
    shutil.copy2(src,dst); payload['selected_adapter']=dst
    route_path=f'{outroot}/phase1403_selected_world_instructions.json'
    json.dump(rows[selected]['routed_instructions'],open(route_path,'w'),indent=2)
    payload['selected_instruction_routes']=route_path
else:
    payload['selected_adapter']=None
    payload['selected_instruction_routes']=None
json.dump(payload,open(root+'/selection.json','w'),indent=2)
print(json.dumps(payload,indent=2))
PY
touch "$OUTROOT/phase1403b_direct_world_selection.complete"

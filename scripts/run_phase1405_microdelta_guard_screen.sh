#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
OUTROOT=/root/blockdata1/eiwam_paper_ablation
OUT="$OUTROOT/phase1405_microdelta_guard_screen"
VARIANTS="$OUTROOT/phase1405_microdelta_variants"
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
mkdir -p "$OUT" "$VARIANTS"
export PYTHONPATH="$ROOT/src:$ROOT/scripts:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

while [[ ! -e "$OUTROOT/phase1404_routed_final_ablation/complete" ]]; do sleep 10; done
"$SPY" "$ROOT/scripts/make_phase1405_microdelta_variants.py" \
  --source "$OUTROOT/phase1403_direct_world_d0025/adapter_final.pt" \
  --output-root "$VARIANTS"

run_variant() {
  local name=$1 port=$2
  local out="$OUT/$name"; mkdir -p "$out"
  "$SPY" "$ROOT/scripts/serve_sparse_wam_libero_phase37.py" \
    --checkpoint "$BASE" --manifest "$MANIFEST" \
    --phase-plan-map "$ROOT/manifests/phase39_book_phase_plan.json" \
    --action-samples-overrides "$ROOT/manifests/phase43_action_samples_overrides.json" \
    --gripper-inference-mode flow --minimum-open-calls 4 \
    --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
    --world-innovation-checkpoint "$VARIANTS/${name}.pt" --world-innovation-mode latent \
    --dynamics-top-k-override 2 --memory-cap-gib 16 \
    --host 127.0.0.1 --port "$port" >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
  trap cleanup EXIT
  for _ in $(seq 1 120); do
    grep -q '"ready": true' "$out/server.log" 2>/dev/null && break
    kill -0 "$server_pid" 2>/dev/null || { cat "$out/server.log" >&2; return 1; }
    sleep 1
  done
  "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial --task-ids 0 --num-trials 8 \
    --initial-state-indices 13 14 15 16 17 18 26 27 \
    --max-steps 300 --img-size 64 --use-wrist --host 127.0.0.1 --port "$port" \
    --video-limit 0 --no-trace --policy-seed 0 --policy-request-timeout 180 \
    --results-json "$out/spatial0.json" --run-name "phase1405-${name}-spatial0" \
    >"$out/spatial0.log" 2>&1
  cleanup; trap - EXIT; touch "$out/complete"
}

run_variant d0005 18958 & p1=$!
run_variant d0010 18959 & p2=$!
failed=0
wait "$p1" || failed=1
wait "$p2" || failed=1
[[ "$failed" -eq 0 ]]

python3 - "$OUT" "$OUTROOT" "$VARIANTS" <<'PY'
import json,shutil,sys
root,outroot,variants=sys.argv[1:]
rows={'baseline':{'successes':4,'trials':8,'rate':0.5,'source':'paired prior guard 4/4 + hard-negative 0/4'}}
for tag in ('d0005','d0010'):
    x=json.load(open(f'{root}/{tag}/spatial0.json')); t=x['libero_spatial']['tasks'][0]
    rows[tag]={'successes':int(t['successes']),'trials':int(t['trials']),'rate':t['success_rate'],'language':t['language']}
ranked=sorted(('d0005','d0010'),key=lambda k:(-rows[k]['successes'],k))
selected=ranked[0] if rows[ranked[0]]['successes']>4 else 'baseline'
payload={'schema':'ei-wam.phase1405-microdelta-guard-screen.v1','states':[13,14,15,16,17,18,26,27],'state_roles':['hard','guard','guard','guard','guard','hard','hard','hard'],'final_states_sealed':list(range(10)),'rows':rows,'selected':selected}
if selected!='baseline':
    dst=f'{outroot}/phase1405_selected_microdelta_world_adapter.pt'; shutil.copy2(f'{variants}/{selected}.pt',dst)
    route=f'{outroot}/phase1405_selected_world_instructions.json'; json.dump([rows[selected]['language']],open(route,'w'),indent=2)
    payload.update(selected_adapter=dst,selected_instruction_routes=route)
else: payload.update(selected_adapter=None,selected_instruction_routes=None)
json.dump(payload,open(root+'/selection.json','w'),indent=2); print(json.dumps(payload,indent=2))
PY
touch "$OUTROOT/phase1405_microdelta_selection.complete"

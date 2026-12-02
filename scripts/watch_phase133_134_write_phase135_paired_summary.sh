#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
V2="${ROOT}/results/phase133_rlbench_point_route_v2_pilot20_gate/point_r256/trainheldout_summary.json"
V1="${ROOT}/results/phase134_rlbench_point_route_v1_paired_control/point_r256/trainheldout_summary.json"
OUT="${ROOT}/results/phase135_rlbench_point_route_v2_paired_ablation"
while [[ ! -s "${V2}" || ! -s "${V1}" ]]; do sleep 20; done
mkdir -p "${OUT}"
/root/miniconda3/envs/libero/bin/python - "${V1}" "${V2}" "${OUT}/paired_summary.json" <<'PY'
import json, pathlib, sys
v1=json.loads(pathlib.Path(sys.argv[1]).read_text()); v2=json.loads(pathlib.Path(sys.argv[2]).read_text())
tasks=sorted(set(v1['per_task'])|set(v2['per_task']))
per={t:{'v1_success_rate':v1['per_task'][t]['success_rate'],'v2_success_rate':v2['per_task'][t]['success_rate'],'delta':v2['per_task'][t]['success_rate']-v1['per_task'][t]['success_rate']} for t in tasks}
payload={'schema':'sparseroute-wam.rlbench-phase135-point-v2-paired-ablation.v1','paired_seed_protocol':True,'selection_split':'trainheldout','validation_used':False,'sealed_test_used':False,'tasks':tasks,'per_task':per,'v1_successes':v1['successes'],'v2_successes':v2['successes'],'trials_per_model':v1['trials'],'macro_delta':v2['macro_task_success_rate']-v1['macro_task_success_rate']}
out=pathlib.Path(sys.argv[3]); temporary=out.with_suffix('.tmp'); temporary.write_text(json.dumps(payload,indent=2)+'\n'); temporary.replace(out); print(json.dumps(payload,indent=2))
PY

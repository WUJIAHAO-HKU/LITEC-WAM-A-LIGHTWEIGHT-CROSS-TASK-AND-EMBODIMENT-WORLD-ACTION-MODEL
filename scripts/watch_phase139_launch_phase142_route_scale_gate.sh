#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
P130="${ROOT}/results/phase130_rlbench_point_route_full90_sweep"
OUT="${ROOT}/results/phase142_rlbench_point_route_scale_gate_isolated_after_full90"
PORT_BASE="${PORT_BASE:-13250}"
DISPLAY_BASE="${DISPLAY_BASE:-650}"

# Keep the selection gate free of CUDA scheduling contention from training.
for config in point_r128 point_r256 point_r256_posefrozen point_r256_warmfull; do
  while [[ ! -s "${P130}/${config}/summary.json" ]]; do sleep 20; done
done
selected="$(/root/miniconda3/envs/libero/bin/python - "${P130}" <<'PY'
import json, pathlib, sys
root=pathlib.Path(sys.argv[1])
names=("point_r128","point_r256","point_r256_posefrozen","point_r256_warmfull")
print(min(names,key=lambda name:json.loads((root/name/"summary.json").read_text())["best_selection_score"]))
PY
)"
CHECKPOINT="${P130}/${selected}/route_best.pt"
[[ -s "${CHECKPOINT}" ]] || { echo "missing full90 checkpoint: ${CHECKPOINT}" >&2; exit 8; }
mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"
printf '%s\n' "${selected}" >"${OUT}/offline_selected.txt"

tasks=(open_box pick_and_lift plug_charger_in_power_supply)
scales=(1.0 0.5 0.25)
names=(scale100 scale050 scale025)
policy_pids=()
runner_rc=0

cleanup() {
  for pid in "${policy_pids[@]:-}"; do
    cmd="$(ps -p "${pid}" -o cmd= 2>/dev/null || true)"
    if [[ "${cmd}" == *run_eiwam_rlbench.py* && "${cmd}" == *"${CHECKPOINT}"* ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT

cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
index=0
for config_index in 0 1 2; do
  scale="${scales[$config_index]}"; name="${names[$config_index]}"
  mkdir -p "${OUT}/${name}/policy_logs" "${OUT}/${name}/trainheldout"
  for task_index in 0 1 2; do
    for trial in 0 1; do
      port=$((PORT_BASE + index)); log="${OUT}/${name}/policy_logs/port_${port}.log"
      nohup /root/miniconda3/envs/libero/bin/python -u scripts/run_eiwam_rlbench.py \
        --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
        --rlbench-root "${RL_ROOT}" --host 127.0.0.1 --port "${port}" \
        --anchor-weight 1.0 --chunk-exec-steps 4 \
        --position-only-tasks reach_target \
        --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
        --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
        --keypose-route-checkpoint "${CHECKPOINT}" \
        --keypose-route-tasks "${tasks[@]}" \
        --keypose-route-window 2 --keypose-route-threshold 1.0 \
        --keypose-route-min-step 2 --keypose-route-horizon 4 \
        --keypose-route-cooldown 0 --keypose-route-max-triggers 100 \
        --keypose-route-limit-scale "${scale}" >"${log}" 2>&1 </dev/null &
      policy_pids+=("$!"); echo "$!" >"${OUT}/${name}/policy_logs/port_${port}.pid"
      index=$((index + 1))
    done
  done
  config_start=$((config_index * 6))
  config_end=$((config_start + 5))
  for _ in $(seq 1 360); do
    ready=0
    for policy_index in $(seq "${config_start}" "${config_end}"); do
      port=$((PORT_BASE + policy_index)); pid="${policy_pids[$policy_index]}"
      log="${OUT}/${name}/policy_logs/port_${port}.log"
      if grep -q 'serving official 8-D actions' "${log}"; then
        ready=$((ready + 1))
      elif ! kill -0 "${pid}" 2>/dev/null; then
        cat "${log}" >&2; exit 3
      fi
    done
    [[ "${ready}" -eq 6 ]] && break
    sleep 1
  done
  [[ "${ready:-0}" -eq 6 ]] || exit 4

  eval_pids=()
  for task_index in 0 1 2; do
    task="${tasks[$task_index]}"
    for trial in 0 1; do
      seed=$((731000 + task_index * 10 + trial))
      local_index=$((task_index * 2 + trial))
      policy_index=$((config_start + local_index))
      port=$((PORT_BASE + policy_index)); display=$((DISPLAY_BASE + local_index))
      shard="${OUT}/${name}/trainheldout/${task}_seed${seed}"
      mkdir -p "${shard}/videos"
      (
        cd "${RL_ROOT}"
        source env/activate_rlbench.sh
        bash env/start_xorg_headless.sh "${display}"
        export DISPLAY=":${display}"
        export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
        "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
          --tasks "${task}" --variations 0 --episodes-per-variation 1 \
          --seed-base "${seed}" --max-steps 400 --image-size 64 \
          --use-point-cloud --environment-step-timeout-seconds 60 --headless \
          --host 127.0.0.1 --port "${port}" --video-dir "${shard}/videos" \
          --results-json "${shard}/${task}.json"
      ) >"${shard}/evaluator.log" 2>&1 &
      eval_pids+=("$!")
    done
  done
  for pid in "${eval_pids[@]}"; do
    if ! wait "${pid}"; then runner_rc=1; fi
  done
  for policy_index in $(seq "${config_start}" "${config_end}"); do
    pid="${policy_pids[$policy_index]}"
    kill "${pid}" 2>/dev/null || true
  done
done

/root/miniconda3/envs/libero/bin/python - "${OUT}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
sources = {
    "scale100": root / "scale100" / "trainheldout",
    "scale050": root / "scale050" / "trainheldout",
    "scale025": root / "scale025" / "trainheldout",
}
scales = {"scale100": 1.0, "scale050": 0.5, "scale025": 0.25}
configs = {}
for name, source in sources.items():
    rows = []
    for path in sorted(source.glob("*_seed*/*.json")):
        rows.extend(json.loads(path.read_text()).get("rollouts", []))
    per = {}
    for rollout in rows:
        row = per.setdefault(rollout["task"], {"successes": 0, "trials": 0, "errors": 0, "recoveries": 0, "steps": 0})
        row["successes"] += int(bool(rollout.get("success")))
        row["trials"] += 1
        row["errors"] += int(bool(rollout.get("error")))
        row["recoveries"] += int(rollout.get("recovery_count", 0))
        row["steps"] += int(rollout.get("steps", 0))
    for row in per.values():
        row["success_rate"] = row["successes"] / row["trials"]
    configs[name] = {
        "scale": scales[name], "per_task": per,
        "successes": sum(row["successes"] for row in per.values()),
        "trials": sum(row["trials"] for row in per.values()),
        "errors": sum(row["errors"] for row in per.values()),
        "recoveries": sum(row["recoveries"] for row in per.values()),
        "steps": sum(row["steps"] for row in per.values()),
    }
if any(row["trials"] != 6 for row in configs.values()):
    raise RuntimeError(f"incomplete paired scale gate: {configs}")
selected = min(configs, key=lambda name: (
    -configs[name]["successes"], configs[name]["errors"],
    configs[name]["recoveries"], configs[name]["steps"], -configs[name]["scale"],
))
payload = {
    "schema": "sparseroute-wam.rlbench-phase142-route-scale-trainheldout.v1",
    "selection_split": "trainheldout", "validation_used": False, "sealed_test_used": False,
    "checkpoint_selection": "phase130_full90_offline_score",
    "offline_selected": (root / "offline_selected.txt").read_text().strip(),
    "paired_seeds": [731000, 731001, 731010, 731011, 731020, 731021],
    "configs": configs, "selected": selected, "selected_scale": configs[selected]["scale"],
}
(root / "selected_scale.txt").write_text(f'{configs[selected]["scale"]}\n')
temporary = root / "summary.json.tmp"
temporary.write_text(json.dumps(payload, indent=2) + "\n")
temporary.replace(root / "summary.json")
print(json.dumps(payload, indent=2))
PY

exit "${runner_rc}"

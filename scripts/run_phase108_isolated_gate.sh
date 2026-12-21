#!/usr/bin/env bash
set -uo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT_BASE="${PORT_BASE:-12759}"
POLICY_PIDS="${POLICY_PIDS:?POLICY_PIDS must list one Phase108 policy PID per rollout}"
SPLIT="${SPLIT:-trainheldout}"
SEED_BASE="${SEED_BASE:-730090}"
DISPLAY_BASE="${DISPLAY_BASE:-170}"
COUNT="${COUNT:-5}"
TASK="${TASK:-open_box}"
OUT="${OUT:-${ROOT}/results/phase108_rlbench_openbox_pose_tube_latch/${SPLIT}_isolated_seed${SEED_BASE}_${COUNT}}"

read -r -a policy_pids <<<"${POLICY_PIDS}"
if [[ "${#policy_pids[@]}" -ne "${COUNT}" ]]; then
  echo "expected ${COUNT} policy PIDs, got ${#policy_pids[@]}" >&2
  exit 3
fi
for ((i=0; i<COUNT; i++)); do
  port=$((PORT_BASE + i))
  policy_pid="${policy_pids[$i]}"
  policy_cmd="$(ps -p "${policy_pid}" -o cmd= || true)"
  if [[ "${policy_cmd}" != *"--port ${port}"* \
     || "${policy_cmd}" != *"contact_recovery_pose_train.json"* \
     || "${policy_cmd}" != *"--gripper-latch-tasks"* ]]; then
    echo "refusing unverified Phase108 policy pid=${policy_pid} port=${port}: ${policy_cmd}" >&2
    exit 4
  fi
done

mkdir -p "${OUT}/shards" "${OUT}/videos" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

if [[ "${SPLIT}" == "validation" ]]; then
  protocol_args=(
    --protocol-manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json"
    --split validation
  )
else
  protocol_args=(--variations 0)
fi

pids=()
for ((i=0; i<COUNT; i++)); do
  seed=$((SEED_BASE + i))
  display=$((DISPLAY_BASE + i))
  port=$((PORT_BASE + i))
  shard="${OUT}/shards/seed_${seed}"
  mkdir -p "${shard}/videos"
  (
    cd "${RL_ROOT}"
    # shellcheck disable=SC1091
    source env/activate_rlbench.sh
    bash env/start_xorg_headless.sh "${display}"
    export DISPLAY=":${display}"
    export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
    "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
      --tasks "${TASK}" "${protocol_args[@]}" \
      --episodes-per-variation 1 --seed-base "${seed}" \
      --max-steps 400 --environment-step-timeout-seconds 60 \
      --headless --host 127.0.0.1 --port "${port}" \
      --video-dir "${shard}/videos" --results-json "${shard}/${TASK}.json"
  ) >"${shard}/evaluator.log" 2>&1 &
  pids+=("$!")
done

runner_rc=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    runner_rc=1
  fi
done

/root/miniconda3/envs/libero/bin/python - "${OUT}" "${COUNT}" "${SPLIT}" "${TASK}" <<'PY'
import glob
import json
import pathlib
import sys

out = pathlib.Path(sys.argv[1])
expected = int(sys.argv[2])
split = sys.argv[3]
task = sys.argv[4]
paths = sorted(glob.glob(str(out / "shards" / "seed_*" / f"{task}.json")))
rollouts = []
template = None
for path in paths:
    data = json.loads(pathlib.Path(path).read_text())
    template = template or data
    rollouts.extend(data.get("rollouts", []))
if template is None:
    raise SystemExit("no completed phase108 shards")
successes = sum(bool(item.get("success")) for item in rollouts)
errors = sum(bool(item.get("error")) for item in rollouts)
merged = dict(template)
merged.update({
    "protocol": "phase108_train_only_gate" if split == "trainheldout" else "mt15_v1",
    "split": split,
    "seed_base": min((item.get("seed", 10**18) for item in rollouts), default=None),
    "episodes_per_task": expected,
    "completed_rollouts": len(rollouts),
    "expected_rollouts": expected,
    "evaluation_complete": len(rollouts) == expected,
    "overall_mean_success_rate": successes / len(rollouts) if rollouts else 0.0,
    "per_task_success_rate": {task: successes / len(rollouts) if rollouts else 0.0},
    "rollouts": sorted(rollouts, key=lambda item: item.get("seed", -1)),
    "isolated_process_per_rollout": True,
    "rollout_errors": errors,
})
target = out / f"{task}.json"
target.write_text(json.dumps(merged, indent=2) + "\n")
print(json.dumps({
    "completed": len(rollouts),
    "expected": expected,
    "successes": successes,
    "errors": errors,
    "result": str(target),
}, indent=2))
PY

/root/miniconda3/envs/libero/bin/python \
  "${ROOT}/scripts/summarize_rlbench_closed_loop.py" \
  --result "${OUT}/${TASK}.json" --output "${OUT}/${TASK}.summary.json"

exit "${runner_rc}"

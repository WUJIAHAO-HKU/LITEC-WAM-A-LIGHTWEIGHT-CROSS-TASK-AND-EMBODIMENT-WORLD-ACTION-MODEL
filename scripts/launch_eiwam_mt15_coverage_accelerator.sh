#!/usr/bin/env bash
# Add one train/validation episode for the MT15 shard tails so pilot coverage
# does not wait for the full round-robin collectors to traverse every task.
set -euo pipefail

RL_ROOT="/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench"
MANIFEST="${RL_ROOT}/data/eiwam_mt15_v1_manifest.json"
COLLECTOR="${RL_ROOT}/controlvla_eval/collect_eiwam_mt15_demos.py"
PYTHON="${RL_ROOT}/env/conda-prefix/bin/python"
LOG_DIR="${RL_ROOT}/logs/eiwam_mt15_coverage_accelerator"
PID_DIR="${LOG_DIR}/pids"
DISPLAY_NUMBER="${EIWAM_RLBENCH_DISPLAY_NUMBER:-99}"

mkdir -p "${LOG_DIR}" "${PID_DIR}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"
bash "${RL_ROOT}/env/start_xorg_headless.sh" "${DISPLAY_NUMBER}"

export DISPLAY=":${DISPLAY_NUMBER}"
export COPPELIASIM_ROOT="${RL_ROOT}/simulator/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04"
export LD_LIBRARY_PATH="${COPPELIASIM_ROOT}:${RL_ROOT}/vendor/system-libs/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="${COPPELIASIM_ROOT}"
export PYTHONPATH="${RL_ROOT}/rlbench_upstream:${RL_ROOT}/controlvla_eval:${PYTHONPATH:-}"
export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
export LP_NUM_THREADS="${EIWAM_RLBENCH_LLVM_THREADS:-8}"
export OMP_NUM_THREADS="${EIWAM_RLBENCH_OMP_THREADS:-4}"

jobs=(
  "train_tail0 4 5 89 90"
  "train_slide_v1 7 8 0 1"
  "train_tail1b 8 10 89 90"
  "train_tail2 13 15 89 90"
  "val_tail0 2 5 99 100"
  "val_slide_v1 7 8 90 91"
  "val_tail1b 8 10 99 100"
  "val_tail2 12 15 99 100"
)

for specification in "${jobs[@]}"; do
  read -r name task_start task_end episode_start episode_end <<<"${specification}"
  pid_file="${PID_DIR}/${name}.pid"
  log_file="${LOG_DIR}/${name}.log"
  if [[ -f "${log_file}" ]] && grep -q "\[collect\] completed=.*failed=0 root=" "${log_file}"; then
    echo "[coverage] ${name} already completed"
    continue
  fi
  if [[ -f "${pid_file}" ]]; then
    pid="$(cat "${pid_file}")"
    if [[ -r "/proc/${pid}/cmdline" ]] && tr '\0' ' ' <"/proc/${pid}/cmdline" | grep -q "collect_eiwam_mt15_demos.py"; then
      echo "[coverage] ${name} already active pid=${pid}"
      continue
    fi
  fi
  nohup setsid "${PYTHON}" "${COLLECTOR}" \
    --manifest "${MANIFEST}" --episodes-per-task 100 \
    --episode-start "${episode_start}" --episode-end "${episode_end}" --episode-chunk 1 \
    --task-start "${task_start}" --task-end "${task_end}" --display "${DISPLAY}" \
    >>"${log_file}" 2>&1 &
  pid=$!
  echo "${pid}" >"${pid_file}"
  echo "[coverage] ${name} pid=${pid}"
done

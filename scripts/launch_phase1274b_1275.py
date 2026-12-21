import os
import subprocess

root = "/root/blockdata/SparseRoute-WAM-Paper"
scripts = root + "/scripts"
adapter = root + "/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
jobs = [
    (
        scripts + "/run_phase1274b_rlbench_put_seed65_retry.py",
        "/root/blockdata1/eiwam_rlbench_results/phase1274b_rlbench_put_seed65_infra_retry",
        "/root/blockdata1/eiwam_rlbench_results/phase1274b_launcher.log",
        "1", "35100", "6010",
    ),
    (
        scripts + "/run_phase1275_rlbench_put_postrelease_retry_selection.py",
        "/root/blockdata1/eiwam_rlbench_results/phase1275_rlbench_put_postrelease_retry_selection",
        "/root/blockdata1/eiwam_rlbench_results/phase1275_launcher.log",
        "2", "35200", "6020",
    ),
]
env = dict(os.environ)
env["PYTHONPATH"] = scripts
for script, out, log, parallel, port, display in jobs:
    os.makedirs(out, exist_ok=True)
    handle = open(log, "ab", buffering=0)
    process = subprocess.Popen(
        ["python3", "-u", script, "--adapter", adapter, "--out", out,
         "--parallel", parallel, "--port-base", port, "--display-base", display],
        cwd=root, env=env, stdout=handle, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
    print(script, process.pid, log)

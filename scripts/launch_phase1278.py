import os
import subprocess

root = "/root/blockdata/SparseRoute-WAM-Paper"
scripts = root + "/scripts"
out = "/root/blockdata1/eiwam_rlbench_results/phase1278_rlbench_put_safe_step_seed65"
log = "/root/blockdata1/eiwam_rlbench_results/phase1278_launcher.log"
adapter = root + "/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
os.makedirs(out, exist_ok=True)
env = dict(os.environ)
env["PYTHONPATH"] = root + "/src:" + scripts
handle = open(log, "ab", buffering=0)
process = subprocess.Popen(
    ["python3", "-u", scripts + "/run_phase1278_rlbench_put_safe_step_seed65.py",
     "--adapter", adapter, "--out", out, "--parallel", "1",
     "--port-base", "35500", "--display-base", "6050"],
    cwd=root, env=env, stdout=handle, stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL, start_new_session=True,
)
print(process.pid)

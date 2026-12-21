#!/usr/bin/env python3
"""Six-seed paired test of world innovation versus zeroed world input."""

from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEEDS = range(20260829, 20260835)


def read(seed, mode):
    p = ROOT / f"results/phase1363_world_{mode}_seed{seed}/result.json"
    d = json.loads(p.read_text(encoding="utf-8")); rows = {}
    for suite in ("libero_spatial", "libero_object"):
        for task in d[suite]["tasks"]:
            r = task["rollouts"][0]; rows[f"{suite}:task{task['task_id']}"] = bool(r["success"])
    return rows


def exact(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2**n)


def main():
    latent = {s: read(s, "latent") for s in SEEDS}; zero = {s: read(s, "zero") for s in SEEDS}
    latent_only = zero_only = 0; per_seed = []
    for s in SEEDS:
        if set(latent[s]) != set(zero[s]) or len(latent[s]) != 20: raise ValueError("pair mismatch")
        ls, zs = sum(latent[s].values()), sum(zero[s].values())
        per_seed.append({"seed": s, "world": ls, "zeroed": zs, "delta": ls-zs})
        latent_only += sum(latent[s][k] and not zero[s][k] for k in latent[s])
        zero_only += sum(zero[s][k] and not latent[s][k] for k in latent[s])
    lsum = sum(x["world"] for x in per_seed); zsum = sum(x["zeroed"] for x in per_seed)
    pos = sum(x["delta"] > 0 for x in per_seed); neg = sum(x["delta"] < 0 for x in per_seed)
    result = {
        "schema": "ei-wam.phase1363-multiseed-world.v1",
        "protocol": {"seeds": list(SEEDS), "tasks_per_seed": 20, "paired_rollouts": 120, "state": 0},
        "world": {"successes": lsum, "trials": 120, "rate": lsum/120},
        "zeroed": {"successes": zsum, "trials": 120, "rate": zsum/120},
        "delta_percentage_points": 100*(lsum-zsum)/120,
        "discordant": {"world_only": latent_only, "zeroed_only": zero_only},
        "paired_exact_mcnemar_p": exact(latent_only, zero_only),
        "per_seed": per_seed, "seed_sign_test_p": exact(pos, neg),
    }
    out=ROOT/"results/phase1363_multiseed_world_summary.json"; out.write_text(json.dumps(result,indent=2),encoding="utf-8"); print(json.dumps(result,indent=2))


if __name__ == "__main__": main()

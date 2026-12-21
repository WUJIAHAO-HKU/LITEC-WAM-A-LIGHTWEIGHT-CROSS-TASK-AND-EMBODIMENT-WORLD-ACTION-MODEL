#!/usr/bin/env python3
"""Aggregate 6 seeds x 20 tasks x 4 fixed states for world feedback."""

from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEEDS = range(20260829, 20260835)


def read(path: Path):
    d=json.loads(path.read_text(encoding="utf-8")); rows={}
    for suite in ("libero_spatial","libero_object"):
        for task in d[suite]["tasks"]:
            for r in task["rollouts"]:
                rows[(suite,task["task_id"],r["initial_state_index"])]=bool(r["success"])
    return rows


def exact(a,b):
    n=a+b
    return 1.0 if n==0 else min(1.0,2*sum(math.comb(n,k) for k in range(min(a,b)+1))/2**n)


def paths(seed,mode):
    state0=ROOT/f"results/phase1363_world_{mode}_seed{seed}/result.json"
    if seed==20260829:
        name="world" if mode=="latent" else "world_zeroed"
        extra=ROOT/f"results/phase1361_world_innovation_{name}_seed20260829/result.json"
    else:
        extra=ROOT/f"results/phase1364_world_{mode}_seed{seed}/result.json"
    return state0,extra


def main():
    W={};Z={}; per=[]; wo=zo=0
    for seed in SEEDS:
        W[seed]={};Z[seed]={}
        for p in paths(seed,"latent"): W[seed].update(read(p))
        for p in paths(seed,"zero"): Z[seed].update(read(p))
        if set(W[seed])!=set(Z[seed]) or len(W[seed])!=80: raise ValueError(f"pair mismatch {seed}")
        ws,zs=sum(W[seed].values()),sum(Z[seed].values())
        per.append({"seed":seed,"world":ws,"zeroed":zs,"delta":ws-zs})
        wo+=sum(W[seed][k] and not Z[seed][k] for k in W[seed])
        zo+=sum(Z[seed][k] and not W[seed][k] for k in W[seed])
    ws=sum(x["world"] for x in per);zs=sum(x["zeroed"] for x in per)
    pos=sum(x["delta"]>0 for x in per);neg=sum(x["delta"]<0 for x in per)
    result={
      "schema":"ei-wam.phase1364-multistate-world.v1",
      "protocol":{"seeds":list(SEEDS),"tasks_per_seed":20,"states":[0,1,2,3],"paired_rollouts":480},
      "world":{"successes":ws,"trials":480,"rate":ws/480},
      "zeroed":{"successes":zs,"trials":480,"rate":zs/480},
      "delta_percentage_points":100*(ws-zs)/480,
      "discordant":{"world_only":wo,"zeroed_only":zo},
      "paired_exact_mcnemar_p":exact(wo,zo),"per_seed":per,"seed_sign_test_p":exact(pos,neg),
    }
    out=ROOT/"results/phase1364_multistate_world_summary.json";out.write_text(json.dumps(result,indent=2),encoding="utf-8");print(json.dumps(result,indent=2))


if __name__=="__main__":main()

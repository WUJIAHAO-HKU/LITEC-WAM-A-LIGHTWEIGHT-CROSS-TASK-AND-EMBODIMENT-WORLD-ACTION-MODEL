#!/usr/bin/env python3
from __future__ import annotations
import json
from math import comb
from pathlib import Path

ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEEDS = tuple(range(20260829, 20260835))

def rows(name: str, seed: int) -> list[dict]:
    p = ROOT / "results" / f"phase1320_world_rerank_{name}_seed{seed}" / "result.json"
    d = json.loads(p.read_text())
    out = [r for suite in ("libero_spatial", "libero_object")
           for task in d[suite]["tasks"] for r in task["rollouts"]]
    if len(out) != 20: raise RuntimeError(f"{p}: {len(out)} rows")
    return out

def sign_flip(ds: list[int]) -> float:
    obs=abs(sum(ds)); n=len(ds)
    return sum(abs(sum(v if m&(1<<i) else -v for i,v in enumerate(ds)))>=obs for m in range(1<<n))/(1<<n)

def mcnemar(b: int,c: int)->float:
    n=b+c
    return 1.0 if n==0 else min(1.0,2*sum(comb(n,k) for k in range(min(b,c)+1))/(2**n))

def main()->None:
    a_all=[]; b_all=[]; per=[]
    for seed in SEEDS:
        a=[bool(r["success"]) for r in rows("world_score",seed)]
        b=[bool(r["success"]) for r in rows("mean",seed)]
        per.append({"seed":seed,"world_score":sum(a),"mean":sum(b),"delta":sum(a)-sum(b)})
        a_all+=a; b_all+=b
    ao=sum(a and not b for a,b in zip(a_all,b_all)); bo=sum(b and not a for a,b in zip(a_all,b_all))
    result={"schema":"sparseroute-wam.phase1320-world-rerank.v1",
            "protocol":{"tasks":20,"state":0,"seeds":list(SEEDS),"paired_rollouts":120,
                        "action_samples":4,"deterministic_inference":True},
            "world_score":{"successes":sum(a_all),"trials":120,"rate":sum(a_all)/120},
            "mean":{"successes":sum(b_all),"trials":120,"rate":sum(b_all)/120},
            "delta_percentage_points":100*(sum(a_all)-sum(b_all))/120,
            "per_seed":per,"paired_exact_sign_flip_p":sign_flip([x["delta"] for x in per]),
            "discordant":{"world_score_only":ao,"mean_only":bo},"paired_exact_mcnemar_p":mcnemar(ao,bo)}
    (ROOT/"results/phase1320_world_rerank_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()

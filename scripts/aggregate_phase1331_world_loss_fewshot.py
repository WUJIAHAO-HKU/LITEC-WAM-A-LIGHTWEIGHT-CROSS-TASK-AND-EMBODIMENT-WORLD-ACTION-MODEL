#!/usr/bin/env python3
from __future__ import annotations
import json
from math import comb
from pathlib import Path

ROOT=Path("/root/blockdata/SparseRoute-WAM-Paper")
SEEDS=tuple(range(20260829,20260835))

def rows(kind,seed):
 p=ROOT/"results"/f"phase1331_fewshot5_{kind}_seed{seed}"/"result.json"
 d=json.loads(p.read_text())
 out=[r for suite in ("libero_spatial","libero_object") for task in d[suite]["tasks"] for r in task["rollouts"]]
 if len(out)!=100: raise RuntimeError(f"{p}: expected 100, got {len(out)}")
 return out

def sign_flip(ds):
 obs=abs(sum(ds));n=len(ds)
 return sum(abs(sum(v if mask&(1<<i) else -v for i,v in enumerate(ds)))>=obs for mask in range(1<<n))/(1<<n)

def mcnemar(b,c):
 n=b+c
 return 1.0 if n==0 else min(1.0,2*sum(comb(n,k) for k in range(min(b,c)+1))/(2**n))

def main():
 world=[]; action=[]; per=[]
 for seed in SEEDS:
  w=[bool(r["success"]) for r in rows("world_joint",seed)]
  a=[bool(r["success"]) for r in rows("action_only",seed)]
  world+=w; action+=a
  per.append({"seed":seed,"world_joint":sum(w),"action_only":sum(a),"delta":sum(w)-sum(a)})
 wo=sum(w and not a for w,a in zip(world,action)); ao=sum(a and not w for w,a in zip(world,action))
 result={
  "schema":"sparseroute-wam.phase1331-world-loss-fewshot.v1",
  "protocol":{"train_demos_per_task":5,"train_demo_fraction":0.125,"tasks":20,"states":[0,1,2,3,4],"seeds":list(SEEDS),"paired_rollouts":600,"success_labels_used_for_selection":False},
  "world_joint":{"successes":sum(world),"trials":len(world),"rate":sum(world)/len(world)},
  "action_only":{"successes":sum(action),"trials":len(action),"rate":sum(action)/len(action)},
  "delta_percentage_points":100*(sum(world)-sum(action))/len(world),
  "per_seed":per,"paired_exact_sign_flip_p":sign_flip([x["delta"] for x in per]),
  "discordant":{"world_joint_only":wo,"action_only_only":ao},"paired_exact_mcnemar_p":mcnemar(wo,ao),
 }
 out=ROOT/"results/phase1331_world_loss_fewshot_summary.json"
 out.write_text(json.dumps(result,indent=2)+"\n")
 print(json.dumps(result,indent=2))

if __name__=="__main__": main()

#!/usr/bin/env python3
"""Precompute mmap-friendly PointRoute features from Phase125 RGB-D episodes."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_keypose_route import build_point_route_features
from train_phase126_rlbench_point_route import pointcloud_from_depth


def cache_paths(source: Path, source_root: Path, cache_root: Path) -> tuple[Path, Path]:
    relative = source.relative_to(source_root)
    return (
        cache_root / relative.with_suffix(".points.npy"),
        cache_root / relative.with_suffix(".states.npy"),
    )


def process_one(arguments: tuple[str, str, str, int]) -> dict:
    source_text, source_root_text, cache_root_text, grid_size = arguments
    source=Path(source_text); source_root=Path(source_root_text); cache_root=Path(cache_root_text)
    points_path, states_path = cache_paths(source, source_root, cache_root)
    with np.load(source, allow_pickle=False) as data:
        frames=len(data["ee_pose"])
        if points_path.exists() and states_path.exists():
            try:
                if np.load(points_path,mmap_mode="r").shape==(frames,2*grid_size*grid_size,8) and np.load(states_path,mmap_mode="r").shape==(frames,8):
                    return {"source":str(source.relative_to(source_root)),"frames":frames,"skipped":True}
            except Exception:
                pass
        features=[]
        for index in range(frames):
            front_points=pointcloud_from_depth(data["front_depth"][index],data["front_extrinsics"][index],data["front_intrinsics"][index])
            wrist_points=pointcloud_from_depth(data["wrist_depth"][index],data["wrist_extrinsics"][index],data["wrist_intrinsics"][index])
            features.append(build_point_route_features(data["front_rgb"][index],data["wrist_rgb"][index],front_points,wrist_points,data["ee_pose"][index,:3],grid_size))
        points=np.stack(features).astype(np.float16)
        states=np.concatenate((np.asarray(data["ee_pose"],np.float32),np.asarray(data["gripper"],np.float32)[:,None]),axis=1)
    points_path.parent.mkdir(parents=True,exist_ok=True)
    points_tmp=points_path.with_name(f".{points_path.name}.{os.getpid()}.npy")
    states_tmp=states_path.with_name(f".{states_path.name}.{os.getpid()}.npy")
    np.save(points_tmp,points,allow_pickle=False); np.save(states_tmp,states,allow_pickle=False)
    os.replace(points_tmp,points_path); os.replace(states_tmp,states_path)
    return {"source":str(source.relative_to(source_root)),"frames":frames,"skipped":False}


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--data-root",type=Path,required=True); parser.add_argument("--cache-root",type=Path,required=True); parser.add_argument("--workers",type=int,default=12); parser.add_argument("--grid-size",type=int,default=16); parser.add_argument("--expected-episodes",type=int,default=120); parser.add_argument("--summary",type=Path,required=True); args=parser.parse_args()
    data_root=args.data_root.resolve(); cache_root=args.cache_root.resolve(); sources=sorted(data_root.glob("*/variation*/episode*.npz"))
    if len(sources)!=args.expected_episodes: raise RuntimeError(f"expected {args.expected_episodes} episodes, found {len(sources)}")
    jobs=[(str(p),str(data_root),str(cache_root),args.grid_size) for p in sources]; rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(process_one,job) for job in jobs]
        for future in as_completed(futures):
            row=future.result(); rows.append(row); print(f"[point-cache] {len(rows)}/{len(jobs)} {row['source']} frames={row['frames']} skipped={row['skipped']}",flush=True)
    payload={"schema":"sparseroute-wam.rlbench-phase125-point-cache.v1","source_split":"train","validation_data_used":False,"test_data_used":False,"episodes":len(rows),"frames":sum(x["frames"] for x in rows),"grid_size":args.grid_size,"cache_root":str(cache_root)}
    args.summary.parent.mkdir(parents=True,exist_ok=True); temporary=args.summary.with_suffix(".json.tmp"); temporary.write_text(json.dumps(payload,indent=2)+"\n"); os.replace(temporary,args.summary); print(json.dumps(payload,indent=2))


if __name__=="__main__": main()

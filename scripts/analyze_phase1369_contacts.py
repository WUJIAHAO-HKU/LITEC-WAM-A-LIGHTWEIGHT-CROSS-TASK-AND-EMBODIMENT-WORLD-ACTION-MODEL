from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np


ROOT = Path(
    "/root/blockdata1/eiwam_rlbench_results/"
    "phase1369_plug_se3_perturbed_geometry_train"
)


def main() -> None:
    paths = sorted(glob.glob(str(ROOT / "shard_*" / "episode_*.npz")))
    counts = np.zeros(3, dtype=np.int64)
    episode_counts: dict[int, list[int]] = {}
    samples = 0
    populated = 0
    first_keys: list[str] | None = None
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            if first_keys is None:
                first_keys = z.files
            if "detected" not in z.files or len(z["detected"]) == 0:
                continue
            populated += 1
            detected = np.asarray(z["detected"], dtype=bool)
            contacts = detected.sum(axis=1).astype(int)
            local = np.bincount(contacts, minlength=3)[:3]
            counts += local
            samples += len(contacts)
            episode = int(np.asarray(z["episode_index"]).reshape(-1)[0])
            episode_counts[episode] = local.tolist()
    print(
        json.dumps(
            {
                "files": len(paths),
                "populated_files": populated,
                "samples": samples,
                "keys": first_keys,
                "contact_class_counts_0_1_2": counts.tolist(),
                "contact_class_fractions_0_1_2": (counts / max(samples, 1)).tolist(),
                "episodes_with_dual_contact": sum(v[2] > 0 for v in episode_counts.values()),
                "episode_count": len(episode_counts),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

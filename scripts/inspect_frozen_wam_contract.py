#!/usr/bin/env python3
"""Print only the checkpoint/data contract needed by route integration."""

from pathlib import Path

import numpy as np

from train_eiwam_rlbench import load_torch
from assert_rlbench_task_isolation import policy
import torch


checkpoint = load_torch(Path(
    "/root/blockdata1/eiwam_rlbench_results/phase1687_rank16_trainonly_safe/adapter_safe.pt"
))
configuration = checkpoint["ei_config"]
for key in (
    "rlbench_tasks", "rlbench_state_dim", "latent_action_dim", "adapter_rank",
    "spatial_grid_size", "spatial_encoder_kind", "highres_query_grid_size",
):
    print(f"{key}={configuration.get(key)}")
print("tasks=", checkpoint.get("tasks"))
print("normalizer=", checkpoint.get("normalizer"))
print("dataset=", checkpoint.get("dataset"))
print("manifest=", checkpoint.get("manifest"))
old = load_torch(Path(
    "/root/blockdata1/eiwam_rlbench_results/phase1455_highres_query32_warmstart_3000/adapter_best.pt"
))
print("old_same_tasks=", old.get("tasks") == checkpoint.get("tasks"))
print("old_config_equal=", old.get("ei_config") == checkpoint.get("ei_config"))
print("old_config_keys_changed=", [key for key in checkpoint["ei_config"]
                                   if checkpoint["ei_config"].get(key) != old["ei_config"].get(key)])
model = policy(Path("/root/blockdata/SparseRoute-WAM-Paper/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"), checkpoint, torch.device("cpu"))
print("hidden=", model.hidden, "context_frames=", model.backbone.context_frames)
print("parameter_counts=", model.parameter_counts())
path = Path("/root/blockdata1/eiwam_rlbench_data/phase1779_dual_task_anchor_recovery/data/pick_and_lift/variation0/episode0.npz")
with np.load(path) as episode:
    print("original_fields=", {key: (episode[key].shape, str(episode[key].dtype)) for key in episode.files})

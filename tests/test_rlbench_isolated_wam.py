#!/usr/bin/env python3
"""Synthetic contract tests for the isolated RLBench EI-WAM branch."""

from __future__ import annotations

import torch
import numpy as np
import pytest
from collections import deque
from pathlib import Path

from sparseroute_wam.data.rlbench_eiwam import (
    RLBenchEIWAMDataset,
    RLBenchEpisode,
    RLBenchNormalizer,
)
from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM, SparseRouteWAM
from run_eiwam_rlbench import (
    Policy,
    contact_recovery_delta,
    contact_recovery_target,
    detect_ee_stagnation,
    predict_reach_target_xyz,
    red_target_measurement,
    should_trigger_correction_gate,
    update_gripper_latch,
    visual_contact_recovery_target,
)
from collect_rlbench_train_corrections import (
    choose_perturbation_frames,
    model_context,
)
from train_eiwam_rlbench_corrections import CorrectionDataset


def tiny_model(
    spatial_grid_size: int = 0,
    spatial_encoder_kind: str = "flat",
    task_action_rank: int = 0,
) -> RLBenchIsolatedSparseRouteWAM:
    backbone = SparseRouteWAM(
        context_frames=3,
        horizon=4,
        state_dim=8,
        action_dim=7,
        language_mode="hash",
        use_wrist=True,
        hidden=32,
        experts=2,
        top_k=1,
    )
    return RLBenchIsolatedSparseRouteWAM(
        backbone,
        rlbench_tasks=15,
        rlbench_state_dim=8,
        latent_action_dim=8,
        adapter_rank=4,
        spatial_grid_size=spatial_grid_size,
        spatial_encoder_kind=spatial_encoder_kind,
        task_action_rank=task_action_rank,
    )


def synthetic_batch(batch_size: int = 2) -> dict[str, torch.Tensor]:
    actions = torch.randn(batch_size, 4, 7) * 0.05
    actions[..., 6] = torch.randint(0, 2, (batch_size, 4)).float()
    return {
        "context_rgb": torch.randn(batch_size, 3, 3, 64, 64),
        "context_wrist": torch.randn(batch_size, 3, 3, 64, 64),
        "robot_state": torch.randn(batch_size, 3, 8),
        "task_index": torch.arange(batch_size) % 15,
        "future_actions": actions,
        "future_rgb": torch.randn(batch_size, 4, 3, 64, 64),
        "phase_labels": torch.randint(0, 5, (batch_size, 4)),
    }


def test_backbone_is_frozen_and_adapter_payload_is_isolated() -> None:
    model = tiny_model()
    assert not any(parameter.requires_grad for parameter in model.backbone.parameters())
    payload = model.adapter_state_dict()
    assert payload
    assert all(name.startswith("rlbench_") for name in payload)
    assert not any(name.startswith("backbone.") for name in payload)


def test_loss_and_sampling_contracts() -> None:
    model = tiny_model()
    batch = synthetic_batch()
    losses = model.rlbench_losses(batch)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert not any(parameter.grad is not None for parameter in model.backbone.parameters())
    assert any(parameter.grad is not None for parameter in model.trainable_parameters())
    model.eval()
    sampled = model.sample_rlbench_actions(batch, steps=2, anchor_weight=1.0)
    assert sampled.shape == (2, 4, 7)
    assert torch.isfinite(sampled).all()


def test_rlbench_update_cannot_change_libero_runtime_output() -> None:
    torch.manual_seed(71)
    model = tiny_model(task_action_rank=4)
    libero = {
        "context_rgb": torch.randn(2, 3, 3, 64, 64),
        "context_wrist": torch.randn(2, 3, 3, 64, 64),
        "robot_state": torch.randn(2, 3, 8),
        "future_actions": torch.randn(2, 4, 7),
        "language_features": torch.randn(2, 64),
    }
    model.eval()
    torch.manual_seed(991)
    with torch.no_grad():
        before = {
            key: value.clone() for key, value in model.forward_libero(libero).items()
        }
    frozen = {
        name: value.detach().clone()
        for name, value in model.backbone.state_dict().items()
    }
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    model.train()
    loss = model.rlbench_losses(synthetic_batch())["total"]
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    assert all(parameter.grad is None for parameter in model.backbone.parameters())
    optimizer.step()
    for name, value in model.backbone.state_dict().items():
        torch.testing.assert_close(value, frozen[name], rtol=0.0, atol=0.0)
    model.eval()
    torch.manual_seed(991)
    with torch.no_grad():
        after = model.forward_libero(libero)
    assert set(before) == set(after)
    for key in before:
        torch.testing.assert_close(after[key], before[key], rtol=0.0, atol=0.0)


def test_task_action_scale_zero_exactly_restores_base_anchor() -> None:
    model = tiny_model(task_action_rank=4)
    batch = synthetic_batch()
    with torch.no_grad():
        model.rlbench_task_action_down.weight.fill_(0.1)
        model.rlbench_task_action_up[0].fill_(0.2)
        model.rlbench_task_action_up[1].fill_(-0.2)
        context = model.encode_rlbench_context(batch)
        base = model.rlbench_action_anchor(context).reshape(2, 4, 8)
        disabled = model._anchor_latent(
            context, batch["task_index"], task_action_scale=0.0
        )
        enabled = model._anchor_latent(
            context, batch["task_index"], task_action_scale=1.0
        )
    torch.testing.assert_close(disabled, base, rtol=0.0, atol=0.0)
    assert not torch.equal(enabled, base)
    with pytest.raises(ValueError, match="task-action scale"):
        model._anchor_latent(context, batch["task_index"], task_action_scale=1.1)


def test_adapter_reload_is_exact() -> None:
    source = tiny_model()
    target = tiny_model()
    target.load_adapter_state_dict(source.adapter_state_dict(), strict=True)
    for name, value in source.adapter_state_dict().items():
        torch.testing.assert_close(value, target.adapter_state_dict()[name])


def test_spatial_adapter_warmstarts_from_nonspatial_checkpoint() -> None:
    source = tiny_model()
    target = tiny_model(spatial_grid_size=8)
    target.load_adapter_state_dict(source.adapter_state_dict(), strict=False)
    batch = synthetic_batch()
    batch["context_spatial"] = torch.randn(2, 3, 2, 3, 8, 8)
    losses = target.rlbench_losses(batch)
    losses["total"].backward()
    assert target.rlbench_spatial_gate.grad is not None
    assert not any(parameter.grad is not None for parameter in target.backbone.parameters())
    added = target.parameter_counts()["total"] - source.parameter_counts()["total"]
    assert 0 < added < 1_000_000


def test_task_query_spatial_adapter_preserves_isolation_and_gradients() -> None:
    source = tiny_model()
    target = tiny_model(spatial_grid_size=8, spatial_encoder_kind="query_attention")
    target.load_adapter_state_dict(source.adapter_state_dict(), strict=False)
    batch = synthetic_batch()
    batch["context_spatial"] = torch.randn(2, 3, 2, 3, 8, 8)
    losses = target.rlbench_losses(batch)
    losses["total"].backward()
    assert target.rlbench_spatial_query_gate.grad is not None
    assert target.rlbench_spatial_query_stem[0].weight.grad is not None
    assert target.rlbench_spatial_query_condition.weight.grad is not None
    assert not any(parameter.grad is not None for parameter in target.backbone.parameters())
    counts = target.parameter_counts()
    assert counts["trainable_rlbench"] < 2_000_000


def test_flat_plus_query_is_exactly_flat_at_zero_query_gate() -> None:
    source = tiny_model(spatial_grid_size=8, spatial_encoder_kind="flat")
    target = tiny_model(spatial_grid_size=8, spatial_encoder_kind="flat_plus_query")
    target.backbone.load_state_dict(source.backbone.state_dict())
    target.load_adapter_state_dict(source.adapter_state_dict(), strict=False)
    assert target.rlbench_spatial_query_gate.item() == 0.0
    batch = synthetic_batch()
    batch["context_spatial"] = torch.randn(2, 3, 2, 3, 8, 8)
    source.eval(); target.eval()
    with torch.no_grad():
        source_context = source.encode_rlbench_context(batch)
        target_context = target.encode_rlbench_context(batch)
    torch.testing.assert_close(target_context, source_context, rtol=0.0, atol=0.0)


def test_task_action_route_is_zero_init_exact_sparse_and_trainable() -> None:
    torch.manual_seed(7)
    source = tiny_model(spatial_grid_size=8, spatial_encoder_kind="flat_plus_query")
    target = RLBenchIsolatedSparseRouteWAM(
        source.backbone,
        rlbench_tasks=15,
        rlbench_state_dim=8,
        latent_action_dim=8,
        adapter_rank=4,
        spatial_grid_size=8,
        spatial_encoder_kind="flat_plus_query",
        task_action_rank=4,
    )
    target.load_adapter_state_dict(source.adapter_state_dict(), strict=False)
    assert torch.count_nonzero(target.rlbench_task_action_up).item() == 0
    batch = synthetic_batch()
    batch["context_spatial"] = torch.randn(2, 3, 2, 3, 8, 8)
    source.eval(); target.eval()
    with torch.no_grad():
        source_action = source.sample_rlbench_actions(batch, steps=0, anchor_weight=1.0)
        target_action = target.sample_rlbench_actions(batch, steps=0, anchor_weight=1.0)
    torch.testing.assert_close(target_action, source_action, rtol=0.0, atol=0.0)
    target.train()
    losses = target.rlbench_losses(batch)
    losses["total"].backward()
    assert target.rlbench_task_action_up.grad is not None
    assert target.rlbench_task_action_down.weight.grad is not None
    assert not any(parameter.grad is not None for parameter in target.backbone.parameters())


def test_online_context_obeys_training_frame_interval() -> None:
    policy = Policy.__new__(Policy)
    policy.context_frames = 3
    policy.frame_interval = 2
    policy.raw_context_frames = 5
    policy.persistent_initial_frame = False
    values = deque((np.asarray([index]) for index in range(5)), maxlen=5)
    selected = policy._strided_context(values)
    assert [int(value[0]) for value in selected] == [0, 2, 4]
    policy.persistent_initial_frame = True
    selected = policy._strided_context(values, np.asarray([99]))
    assert [int(value[0]) for value in selected] == [99, 2, 4]


def test_correction_context_obeys_interval_and_persistent_initial_frame() -> None:
    history = {
        key: deque((np.asarray([index], dtype=np.float32) for index in range(5)), maxlen=5)
        for key in ("front", "wrist", "state")
    }
    initial = {key: np.asarray([99], dtype=np.float32) for key in history}
    front, wrist, state = model_context(
        history, frame_interval=2, initial=initial, persistent_initial_frame=True
    )
    assert front[:, 0].tolist() == [99.0, 2.0, 4.0]
    assert wrist[:, 0].tolist() == [99.0, 2.0, 4.0]
    assert state[:, 0].tolist() == [99.0, 2.0, 4.0]


def test_correction_frame_selection_stays_inside_train_episode_bounds() -> None:
    qpos = np.zeros((100, 8), dtype=np.float32)
    qpos[:50, -1] = 1.0
    frames = choose_perturbation_frames(qpos, length=100, count=12, lookahead=8)
    assert frames == sorted(set(frames))
    assert 0 < len(frames) <= 12
    assert all(20 <= frame <= 88 for frame in frames)
    assert any(abs(frame - 50) <= 8 for frame in frames)


def test_correction_dataset_preserves_phase82_tensor_contract(tmp_path: Path) -> None:
    payload = tmp_path / "episode_000.npz"
    np.savez_compressed(
        payload,
        context_front=np.zeros((2, 3, 8, 8, 3), dtype=np.uint8),
        context_wrist=np.ones((2, 3, 8, 8, 3), dtype=np.uint8) * 255,
        robot_state=np.zeros((2, 3, 8), dtype=np.float32),
        target_latent=np.zeros((2, 7), dtype=np.float32),
        source_frame=np.asarray([10, 20], dtype=np.int32),
    )
    correction = tmp_path / "manifest.json"
    correction.write_text(
        '{"schema":"sparseroute-wam.rlbench-train-corrections.v1",'
        '"task":"open_box","source_split":"train",'
        '"validation_data_used":false,"test_data_used":false,'
        '"episodes":[{"episode_index":0,"payload":"episode_000.npz"}]}'
    )
    formal = {
        "tasks": ["open_box"],
        "normalization": {"train": {
            "action_mean": [0.0] * 7,
            "action_std": [1.0] * 7,
            "state_mean": [0.0] * 8,
            "state_std": [1.0] * 8,
        }},
    }
    dataset = CorrectionDataset(correction, formal, {0}, spatial_grid_size=4)
    item = dataset[0]
    assert item["context_rgb"].shape == (3, 3, 8, 8)
    assert item["context_wrist"].shape == (3, 3, 8, 8)
    assert item["context_spatial"].shape == (3, 2, 3, 4, 4)
    assert item["robot_state"].shape == (3, 8)
    assert item["target_action"].shape == (7,)
    assert int(item["task_index"]) == 0


def test_reach_target_grounding_uses_strict_rgb_blob_and_camera_ray() -> None:
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[:2, :2] = np.asarray([180, 0, 0], dtype=np.uint8)
    image[3, 3] = np.asarray([140, 60, 20], dtype=np.uint8)
    measurement = red_target_measurement(image)
    assert measurement["pixel_u"] == 0.5
    assert measurement["pixel_v"] == 0.5
    calibration = {
        "coefficients": [2.0] + [0.0] * 9,
        "front_camera_intrinsics": np.eye(3).tolist(),
        "front_camera_extrinsics": np.eye(4).tolist(),
    }
    prediction = predict_reach_target_xyz(image, calibration)
    expected_direction = np.asarray([0.5, 0.5, 1.0], dtype=np.float32)
    expected_direction /= np.linalg.norm(expected_direction)
    np.testing.assert_allclose(prediction, 2.0 * expected_direction, atol=1e-6)


def test_gripper_latch_is_task_isolated_and_monotonic() -> None:
    latch_tasks = frozenset({"pick_and_lift"})
    latched = False
    outputs = []
    for command in (1.0, 1.0, 0.0, 1.0):
        output, latched = update_gripper_latch(
            "pick_and_lift", command, latch_tasks, latched
        )
        outputs.append(output)
    assert outputs == [1.0, 1.0, 0.0, 0.0]
    output, latched = update_gripper_latch(
        "close_fridge", 0.0, latch_tasks, True
    )
    assert output == 0.0
    assert latched is False


def test_contact_recovery_is_train_route_isolated_bounded_and_gripper_conditioned() -> None:
    calibration = {
        "open_box": {
            "ee_xyz": np.asarray([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]], dtype=np.float32),
            "delta_xyz": np.asarray([[0.08, 0.0, 0.0], [0.0, 0.02, 0.0]], dtype=np.float32),
            "gripper": np.asarray([1.0, 0.0], dtype=np.float32),
        }
    }
    delta, distance = contact_recovery_delta(
        "open_box",
        np.asarray([0.0, 0.0, 0.0], dtype=np.float32),
        1.0,
        calibration,
        max_distance_m=0.05,
        max_step_m=0.04,
        neighbors=2,
    )
    np.testing.assert_allclose(delta, [0.04, 0.0, 0.0], atol=1e-6)
    assert distance == 0.0
    missing, _ = contact_recovery_delta(
        "close_box", np.zeros(3, dtype=np.float32), 1.0, calibration, 0.05, 0.04
    )
    assert missing is None
    far, nearest = contact_recovery_delta(
        "open_box", np.ones(3, dtype=np.float32), 1.0, calibration, 0.05, 0.04
    )
    assert far is None and nearest is not None and nearest > 0.05


def test_contact_recovery_stagnation_uses_only_observed_ee_motion() -> None:
    stalled = deque(
        (np.asarray([index * 0.0005, 0.0, 0.0], dtype=np.float32) for index in range(12)),
        maxlen=12,
    )
    moving = deque(
        (np.asarray([index * 0.002, 0.0, 0.0], dtype=np.float32) for index in range(12)),
        maxlen=12,
    )
    assert detect_ee_stagnation(stalled, window=12, threshold_m=0.008)
    assert not detect_ee_stagnation(moving, window=12, threshold_m=0.008)


def test_learned_correction_can_be_strictly_staged_after_contact_recovery() -> None:
    stalled = deque(
        (np.asarray([index * 0.0005, 0.0, 0.0], dtype=np.float32) for index in range(12)),
        maxlen=12,
    )
    common = dict(
        task_name="open_box",
        gate_tasks=frozenset({"open_box"}),
        ee_history=stalled,
        policy_step=80,
        window=12,
        threshold_m=0.008,
        min_step=40,
        remaining=0,
        cooldown_remaining=0,
        after_contact_recovery=True,
        contact_recovery_remaining=0,
    )
    assert not should_trigger_correction_gate(
        **common, contact_recovery_trigger_count=0
    )
    assert should_trigger_correction_gate(
        **common, contact_recovery_trigger_count=1
    )
    assert not should_trigger_correction_gate(
        **{**common, "contact_recovery_remaining": 8},
        contact_recovery_trigger_count=1,
    )


def test_contact_recovery_target_disambiguates_equal_positions_by_orientation() -> None:
    identity = [0.0, 0.0, 0.0, 1.0]
    half_turn_x = [1.0, 0.0, 0.0, 0.0]
    calibration = {
        "open_box": {
            "ee_xyz": np.asarray([[0.0, 0.0, 0.0]] * 2, dtype=np.float32),
            "ee_quat": np.asarray([identity, half_turn_x], dtype=np.float32),
            "delta_xyz": np.asarray([[0.02, 0.0, 0.0], [0.0, 0.02, 0.0]], dtype=np.float32),
            "target_xyz": np.asarray([[0.02, 0.0, 0.0], [0.0, 0.02, 0.0]], dtype=np.float32),
            "target_quat": np.asarray([identity, half_turn_x], dtype=np.float32),
            "gripper": np.asarray([1.0, 1.0], dtype=np.float32),
            "target_gripper": np.asarray([1.0, 0.0], dtype=np.float32),
            "progress": np.asarray([0.1, 0.8], dtype=np.float32),
            "target_progress": np.asarray([0.2, 0.9], dtype=np.float32),
        }
    }
    target, distance, angle, progress = contact_recovery_target(
        "open_box",
        np.asarray([0.0, 0.0, 0.0, *half_turn_x], dtype=np.float32),
        1.0,
        calibration,
        max_distance_m=0.05,
        max_step_m=0.04,
        orientation_weight_m_per_rad=0.04,
        neighbors=1,
        min_progress=0.5,
        progress_slack=0.02,
    )
    assert target is not None
    np.testing.assert_allclose(target[:3], [0.0, 0.02, 0.0], atol=1e-6)
    np.testing.assert_allclose(np.abs(target[3:7]), half_turn_x, atol=1e-6)
    assert target[7] == 0.0
    assert distance == 0.0 and angle == 0.0
    assert progress == pytest.approx(0.9)


def test_visual_recovery_disambiguates_same_pose_with_observable_features() -> None:
    route = {
        "task": {
            "ee_xyz": np.zeros((2, 3), dtype=np.float32),
            "ee_quat": np.asarray([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=np.float32),
            "gripper": np.ones(2, dtype=np.float32),
            "target_xyz": np.asarray([[0.02, 0, 0], [-0.02, 0, 0]], dtype=np.float32),
            "target_quat": np.asarray([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=np.float32),
            "target_gripper": np.ones(2, dtype=np.float32),
            "visual": np.asarray([[1, 0], [0, 1]], dtype=np.float32),
            "progress": np.asarray([0.2, 0.2], dtype=np.float32),
            "target_progress": np.asarray([0.3, 0.3], dtype=np.float32),
        }
    }
    target, distance, angle, visual_distance, progress = visual_contact_recovery_target(
        "task",
        np.asarray([0, 0, 0, 0, 0, 0, 1], dtype=np.float32),
        1.0,
        np.asarray([1, 0], dtype=np.float32),
        route,
        max_distance_m=0.08,
        max_step_m=0.04,
        orientation_weight_m_per_rad=0.04,
        visual_weight_m=0.08,
        pose_candidates=2,
        neighbors=1,
    )
    assert target is not None
    assert target[0] > 0.0
    assert distance == 0.0
    assert angle == 0.0
    assert visual_distance == 0.0
    assert progress == pytest.approx(0.3)


def test_visual_recovery_progress_filter_is_monotonic() -> None:
    route = {
        "task": {
            "ee_xyz": np.zeros((2, 3), dtype=np.float32),
            "ee_quat": np.asarray([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=np.float32),
            "gripper": np.ones(2, dtype=np.float32),
            "target_xyz": np.asarray([[-0.02, 0, 0], [0.02, 0, 0]], dtype=np.float32),
            "target_quat": np.asarray([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=np.float32),
            "target_gripper": np.ones(2, dtype=np.float32),
            "visual": np.asarray([[1, 0], [1, 0]], dtype=np.float32),
            "progress": np.asarray([0.1, 0.8], dtype=np.float32),
            "target_progress": np.asarray([0.2, 0.9], dtype=np.float32),
        }
    }
    target, *_ = visual_contact_recovery_target(
        "task",
        np.asarray([0, 0, 0, 0, 0, 0, 1], dtype=np.float32),
        1.0,
        np.asarray([1, 0], dtype=np.float32),
        route,
        max_distance_m=0.08,
        max_step_m=0.04,
        orientation_weight_m_per_rad=0.04,
        visual_weight_m=0.04,
        pose_candidates=2,
        neighbors=1,
        min_progress=0.75,
        progress_slack=0.02,
    )
    assert target is not None
    assert target[0] > 0.0


def test_episode_memmap_caches_are_bounded_and_close_evictions(tmp_path: Path) -> None:
    episodes = []
    feature_root = tmp_path / "features"
    spatial_root = tmp_path / "spatial"
    for index in range(3):
        episode_path = tmp_path / f"converted_{index}"
        episode_path.mkdir()
        np.save(episode_path / "actions.npy", np.zeros((4, 7), dtype=np.float32))
        np.save(episode_path / "qpos.npy", np.zeros((4, 8), dtype=np.float32))
        episodes.append(
            RLBenchEpisode(
                task="reach_target",
                task_index=0,
                path=episode_path,
                variation=0,
                episode_index=index,
                frames=4,
            )
        )
        cache_relative = Path("reach_target") / "variation_0" / f"episode_{index:03d}.npy"
        (feature_root / cache_relative.parent).mkdir(parents=True, exist_ok=True)
        (spatial_root / cache_relative.parent).mkdir(parents=True, exist_ok=True)
        np.save(feature_root / cache_relative, np.zeros((4, 2, 4), dtype=np.float16))
        np.save(spatial_root / cache_relative, np.zeros((4, 2, 3, 2, 2), dtype=np.uint8))

    normalizer = RLBenchNormalizer(
        action_mean=(0.0,) * 7,
        action_std=(1.0,) * 7,
        state_mean=(0.0,) * 8,
        state_std=(1.0,) * 8,
    )
    dataset = RLBenchEIWAMDataset(
        episodes,
        normalizer=normalizer,
        context_frames=1,
        horizon=1,
        frame_interval=1,
        window_stride=1,
        feature_cache_root=feature_root,
        spatial_cache_root=spatial_root,
        spatial_grid_size=2,
        max_cached_episodes=2,
    )
    first_feature = dataset._features(0)
    first_spatial = dataset._spatial_features(0)
    dataset._features(1)
    dataset._spatial_features(1)
    dataset._features(2)
    dataset._spatial_features(2)

    assert list(dataset._feature_cache) == [1, 2]
    assert list(dataset._spatial_cache) == [1, 2]
    assert first_feature._mmap.closed
    assert first_spatial._mmap.closed
    dataset.close()
    assert not dataset._feature_cache
    assert not dataset._spatial_cache


def test_task_phase_balanced_sampling_equalizes_contact_phases(tmp_path: Path) -> None:
    episodes = []
    for task_index, task in enumerate(("plug_charger_in_power_supply", "reach_target")):
        episode_path = tmp_path / task
        episode_path.mkdir()
        actions = np.zeros((20, 7), dtype=np.float32)
        actions[:, 6] = 1.0
        if task == "plug_charger_in_power_supply":
            actions[6:16, 6] = 0.0
        np.save(episode_path / "actions.npy", actions)
        np.save(episode_path / "qpos.npy", np.zeros((20, 8), dtype=np.float32))
        episodes.append(
            RLBenchEpisode(
                task=task,
                task_index=task_index,
                path=episode_path,
                variation=0,
                episode_index=0,
                frames=20,
            )
        )
    dataset = RLBenchEIWAMDataset(
        episodes,
        normalizer=RLBenchNormalizer(
            action_mean=(0.0,) * 7,
            action_std=(1.0,) * 7,
            state_mean=(0.0,) * 8,
            state_std=(1.0,) * 8,
        ),
        context_frames=1,
        horizon=1,
        frame_interval=1,
        window_stride=1,
    )
    weights = dataset.sampling_weights("task-phase-balanced")
    totals: dict[tuple[str, int], float] = {}
    for window, weight in zip(dataset.windows, weights):
        episode = dataset.episodes[window.episode_index]
        if episode.task == "plug_charger_in_power_supply":
            t = window.timestep
            phase = int(2 * t / 6) if t < 6 else 2 if t < 11 else 3 if t < 14 else 4
        else:
            phase = min(4, int(5 * window.timestep / episode.frames))
        key = (episode.task, phase)
        totals[key] = totals.get(key, 0.0) + float(weight)
    assert len(totals) == 10
    assert max(totals.values()) - min(totals.values()) < 1e-10
    torch.testing.assert_close(
        dataset.sampling_weights("natural"),
        torch.ones(len(dataset), dtype=torch.double),
    )

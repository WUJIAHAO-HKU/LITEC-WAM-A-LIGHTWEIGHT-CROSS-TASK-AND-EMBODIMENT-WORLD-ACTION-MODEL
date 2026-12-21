from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sparseroute_wam.models.put_dualview_delta_expert import (
    PutDualViewDeltaRuntime,
    SparseDualViewDeltaExpert,
    build_transformed_route_action_chunk,
)
from sparseroute_wam.models.rlbench_trajectory_route import RLBenchTrajectoryRoute


def test_sparse_dualview_delta_expert_shapes_and_topk() -> None:
    model = SparseDualViewDeltaExpert(40, 21, 16, width=8, experts=4, top_k=2)
    delta, phase, release, routes, balance = model(
        torch.zeros(3, 40), torch.zeros(3, 21)
    )
    assert delta.shape == (3, 16)
    assert phase.shape == (3, 3)
    assert release.shape == (3,)
    assert routes.shape == (3, 2)
    assert balance.ndim == 0


def _write_dualview_checkpoint(path, task: str, action_proposal: bool = False) -> None:
    config = {
        "input_dim": 40,
        "action_dim": 21,
        "target_dim": 16,
        "width": 8,
        "experts": 4,
        "top_k": 2,
        "future_span_frames": 6,
        "action_proposal_dim": 7 if action_proposal else 0,
    }
    model = SparseDualViewDeltaExpert(
        40, 21, 16, width=8, experts=4, top_k=2,
        action_proposal_dim=config["action_proposal_dim"],
    )
    torch.save(
        {
            "schema": (
                "sparseroute-wam.rlbench-dualview-delta-expert.v2"
                if action_proposal
                else "sparseroute-wam.rlbench-dualview-delta-expert.v1"
            ),
            "task": task,
            "official_validation_used": False,
            "sealed_test_used": False,
            "simulator_privileged_state_used": False,
            "config": config,
            "state_dict": model.state_dict(),
            "normalization": {
                "visual_mean": torch.zeros(40),
                "visual_scale": torch.ones(40),
                "action_mean": torch.zeros(21),
                "action_scale": torch.ones(21),
                "target_scale": torch.ones(16),
            },
            "parameter_count": sum(value.numel() for value in model.parameters()),
        },
        path,
    )


def test_generic_dualview_runtime_accepts_explicit_plug_task(tmp_path) -> None:
    checkpoint = tmp_path / "plug.pt"
    _write_dualview_checkpoint(checkpoint, "plug_charger_in_power_supply")
    runtime = PutDualViewDeltaRuntime(
        checkpoint,
        torch.device("cpu"),
        expected_task="plug_charger_in_power_supply",
    )
    assert runtime.task == "plug_charger_in_power_supply"
    prediction = runtime.predict(np.zeros(40, np.float32), np.zeros(21, np.float32))
    assert prediction["future_delta"].shape == (16,)
    assert 0.0 <= prediction["release_probability"] <= 1.0


def test_default_put_runtime_rejects_plug_checkpoint(tmp_path) -> None:
    checkpoint = tmp_path / "plug.pt"
    _write_dualview_checkpoint(checkpoint, "plug_charger_in_power_supply")
    with pytest.raises(ValueError, match="task mismatch"):
        PutDualViewDeltaRuntime(checkpoint, torch.device("cpu"))


def test_dualview_runtime_exposes_optional_action_proposal(tmp_path) -> None:
    checkpoint = tmp_path / "plug_action.pt"
    _write_dualview_checkpoint(
        checkpoint, "plug_charger_in_power_supply", action_proposal=True
    )
    runtime = PutDualViewDeltaRuntime(
        checkpoint,
        torch.device("cpu"),
        expected_task="plug_charger_in_power_supply",
    )
    prediction = runtime.predict(np.zeros(40, np.float32), np.zeros(21, np.float32))
    assert prediction["proposed_normalized_action"].shape == (7,)


def test_route_action_chunk_uses_next_frame_and_requested_stride() -> None:
    poses = np.zeros((8, 7), np.float32)
    poses[:, 0] = np.arange(8, dtype=np.float32)
    poses[:, 6] = 1.0
    selected = SimpleNamespace(
        ee_pose=poses,
        gripper=np.asarray([1, 1, 0, 0, 0, 1, 1, 1], np.float32),
    )

    class Route:
        def __init__(self) -> None:
            self.selected = selected

        @staticmethod
        def _offset_for_index(index: int) -> np.ndarray:
            return np.asarray([0.1 * index, 0.0, 0.0], np.float32)

        @staticmethod
        def _orientation_for_index(index: int) -> np.ndarray:
            del index
            return np.asarray([0.0, 0.0, 0.0, 1.0], np.float32)

    class Adapter:
        @staticmethod
        def absolute_action_to_latent(
            action: np.ndarray, current_pose: np.ndarray
        ) -> np.ndarray:
            return np.concatenate(
                [action[:3] - current_pose[:3], np.zeros(3), [action[7]]]
            ).astype(np.float32)

    class Normalizer:
        @staticmethod
        def normalize_actions(value: np.ndarray) -> np.ndarray:
            return value

    chunk = build_transformed_route_action_chunk(
        Route(), Adapter(), Normalizer(), 1, horizon=3, frame_interval=2
    ).reshape(3, 7)
    np.testing.assert_allclose(chunk[:, 0], [1.1, 1.1, 1.1], atol=2e-7)
    np.testing.assert_array_equal(chunk[:, 6], [0.0, 0.0, 1.0])


def test_put_endpoint_maximum_correction_is_bounded(tmp_path) -> None:
    with pytest.raises(ValueError, match="maximum correction"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("put_umbrella_in_umbrella_stand",),
            put_endpoint_max_correction_m=0.0,
        )


def test_plug_insertion_candidates_follow_learned_permutation() -> None:
    route = RLBenchTrajectoryRoute.__new__(RLBenchTrajectoryRoute)
    route.plug_zero_residual_retry = False
    route.selected = None
    route.plug_insertion_candidate_order = None
    route.plug_insertion_ranked_candidates = None
    original = route._plug_insertion_candidates()
    order = (6, 2, 0, 4, 1, 5, 3, 7)
    route.set_plug_insertion_candidate_order(order)
    ranked = route._active_plug_insertion_candidates()
    assert ranked[:8] == tuple(original[index] for index in order)
    assert ranked[8:] == original[8:]
    with pytest.raises(ValueError, match="permute 0..7"):
        route.set_plug_insertion_candidate_order((0, 1))


def test_plug_insertion_accepts_bounded_learned_candidate_set() -> None:
    route = RLBenchTrajectoryRoute.__new__(RLBenchTrajectoryRoute)
    route.plug_zero_residual_retry = False
    route.selected = None
    route.plug_insertion_candidate_order = None
    route.plug_insertion_ranked_candidates = None
    candidates = ((0.0, 0.015, 0.0), (-0.010, 0.0, 0.0))
    route.set_plug_insertion_ranked_candidates(candidates)
    assert route._active_plug_insertion_candidates()[:2] == candidates
    with pytest.raises(ValueError, match="bounded search support"):
        route.set_plug_insertion_ranked_candidates(((0.0, 0.025, 0.0),))


def test_world_predicted_regrasp_is_bounded_and_resets_release_guard(tmp_path) -> None:
    route = RLBenchTrajectoryRoute.__new__(RLBenchTrajectoryRoute)
    route.selected_task = "put_umbrella_in_umbrella_stand"
    route.selected = SimpleNamespace(alignment_index=20, path=tmp_path / "episode0.npz")
    route.umbrella_retry_count = 0
    route.umbrella_recovery_phase = None
    route.cursor = 99
    route.grasp_dwell_count = 4
    route.grasp_dwell_complete = True
    route.insertion_dwell_count = 4
    route.insertion_dwell_complete = True
    route.endpoint_release_complete = True
    route.terminal_dwell_count = 9
    route.umbrella_attachment_probe_pose = np.ones(7, np.float32)
    route.put_guard_last_pose = np.ones(7, np.float32)
    route.put_guard_stable_count = 3
    route.put_guard_search_index = 4
    route.put_guard_search_dwell = 2
    route.put_guard_rewind_count = 2
    route.put_guard_release_authorized = True
    route.put_guard_closed_observed = True
    route.put_guard_compensation_logged = True
    route.put_guard_exhausted = True

    assert route.request_world_predicted_umbrella_regrasp()
    assert route.cursor == 6
    assert route.umbrella_retry_count == 1
    assert route.umbrella_recovery_phase == "open"
    assert not route.put_guard_release_authorized
    assert not route.put_guard_exhausted
    assert not route.request_world_predicted_umbrella_regrasp()

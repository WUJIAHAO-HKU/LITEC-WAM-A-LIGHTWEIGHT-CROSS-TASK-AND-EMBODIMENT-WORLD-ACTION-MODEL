import numpy as np
import pytest
import torch

from sparseroute_wam.models.rlbench_keypose_route import (
    RLBenchKeyposeRoute,
    RLBenchObservationProgress,
    advance_observation_progress,
    build_point_route_features,
    split_macro_action,
)


def test_keypose_route_is_task_isolated() -> None:
    torch.manual_seed(4)
    route = RLBenchKeyposeRoute(hidden=16, tasks=3, rank=4)
    context = torch.randn(2, 16)
    task_index = torch.tensor([0, 2])
    with torch.no_grad():
        route.task_up[0].fill_(0.2)
        route.task_up[2].fill_(-0.1)
    output = route(context, task_index)
    assert output.shape == (2, 7)

    route.zero_grad(set_to_none=True)
    output.sum().backward()
    gradient = route.task_up.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient[0]) > 0
    assert torch.count_nonzero(gradient[1]) == 0
    assert torch.count_nonzero(gradient[2]) > 0


def test_keypose_route_validates_contract() -> None:
    route = RLBenchKeyposeRoute(hidden=8, tasks=2, rank=2)
    with pytest.raises(ValueError):
        route(torch.randn(1, 7), torch.tensor([0]))
    with pytest.raises(ValueError):
        route(torch.randn(1, 8), torch.tensor([2]))
    assert route.selected_parameter_count() == 8 * 2 + 2 * 2 + 2 * 7 + 7


def test_macro_action_is_split_once_across_execution_horizon() -> None:
    macro = np.asarray([0.08, -0.04, 0.02, 0.4, -0.2, 0.1, 0.0], np.float32)
    chunk = split_macro_action(macro, horizon=4)
    assert chunk.shape == (4, 7)
    np.testing.assert_allclose(chunk[:, :6].sum(axis=0), macro[:6])
    np.testing.assert_array_equal(chunk[:, 6], np.zeros(4, np.float32))


def test_macro_action_split_rejects_invalid_contract() -> None:
    with pytest.raises(ValueError, match="shape"):
        split_macro_action(np.zeros(6, np.float32), horizon=4)
    with pytest.raises(ValueError, match="positive"):
        split_macro_action(np.zeros(7, np.float32), horizon=0)
    invalid = np.zeros(7, np.float32)
    invalid[0] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        split_macro_action(invalid, horizon=4)


def test_point_features_replace_only_invalid_depth_rays() -> None:
    rgb = np.zeros((2, 2, 3), np.uint8)
    points = np.ones((2, 2, 3), np.float32)
    points[0, 1] = np.asarray([np.nan, np.inf, -np.inf], np.float32)
    features = build_point_route_features(
        rgb, rgb, points, points, np.zeros(3, np.float32), grid_size=2
    )
    assert features.shape == (8, 8)
    assert np.all(np.isfinite(features))
    np.testing.assert_array_equal(features[1, :3], np.zeros(3, np.float32))


def test_observation_progress_is_task_isolated() -> None:
    torch.manual_seed(9)
    model = RLBenchObservationProgress(
        state_dim=8, tasks=3, rank=16, point_width=8, queries=2
    )
    points = torch.randn(2, 12, 8)
    state = torch.randn(2, 8)
    task_index = torch.tensor([0, 2])
    output = model(points, state, task_index)
    assert output.shape == (2,)
    output.sum().backward()
    assert torch.count_nonzero(model.task_up.grad[0]) > 0
    assert torch.count_nonzero(model.task_up.grad[1]) == 0
    assert torch.count_nonzero(model.task_up.grad[2]) > 0


def test_observation_progress_latch_is_monotonic_and_jump_limited() -> None:
    assert advance_observation_progress(None, 0.25) == pytest.approx(0.25)
    assert advance_observation_progress(0.25, 0.10) == pytest.approx(0.25)
    assert advance_observation_progress(0.25, 0.90, 0.15) == pytest.approx(0.40)
    assert advance_observation_progress(0.95, 2.0, 0.15) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="finite"):
        advance_observation_progress(0.2, float("nan"))
    with pytest.raises(ValueError, match="positive"):
        advance_observation_progress(0.2, 0.3, 0.0)

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from sparseroute_wam.models import RLBenchContactRecoveryAdapter


def test_recovery_adapter_is_bounded_noop_at_initialization():
    model = RLBenchContactRecoveryAdapter(32, task_count=4, rank=8)
    context = torch.randn(3, 32)
    nominal = torch.randn(3, 7)
    nominal[:, 6] = torch.tensor([0.0, 1.0, 0.0])
    features = torch.randn(3, 6)
    output = model(context, nominal, features, torch.tensor([0, 1, 3]))
    assert output["corrected_action"].shape == (3, 7)
    torch.testing.assert_close(output["corrected_action"][:, :6], nominal[:, :6])
    assert torch.equal(output["gripper_logit"] >= 0.0, nominal[:, 6] >= 0.5)
    assert output["phase_logits"].shape == (3, 5)
    assert output["recovery_logit"].shape == (3,)


def test_recovery_adapter_residual_bounds_and_task_row_isolation():
    model = RLBenchContactRecoveryAdapter(
        24,
        task_count=3,
        rank=6,
        max_translation_residual_m=0.02,
        max_rotation_residual_rad=0.10,
    )
    with torch.no_grad():
        model.task_action_up[1].fill_(100.0)
    context = torch.ones(2, 24)
    nominal = torch.zeros(2, 7)
    features = torch.ones(2, 6)
    output = model(context, nominal, features, torch.tensor([0, 1]))
    assert torch.allclose(output["continuous_residual"][0], torch.zeros(6))
    assert torch.all(output["continuous_residual"][1, :3].abs() <= 0.020001)
    assert torch.all(output["continuous_residual"][1, 3:].abs() <= 0.100001)


def test_recovery_adapter_only_selected_task_row_gets_gradient():
    model = RLBenchContactRecoveryAdapter(16, task_count=4, rank=4)
    output = model(
        torch.randn(2, 16),
        torch.randn(2, 7),
        torch.randn(2, 6),
        torch.tensor([2, 2]),
    )
    loss = (
        output["corrected_action"].sum()
        + output["phase_logits"].sum()
        + output["recovery_logit"].sum()
    )
    loss.backward()
    assert model.task_action_up.grad is not None
    assert model.task_phase_up.grad is not None
    for task in (0, 1, 3):
        assert torch.count_nonzero(model.task_action_up.grad[task]) == 0
        assert torch.count_nonzero(model.task_phase_up.grad[task]) == 0


@pytest.mark.parametrize(
    "nominal_shape,feature_shape,task_index",
    [
        ((2, 6), (2, 6), torch.tensor([0, 1])),
        ((2, 7), (2, 5), torch.tensor([0, 1])),
        ((2, 7), (2, 6), torch.tensor([0, 3])),
    ],
)
def test_recovery_adapter_rejects_invalid_contracts(
    nominal_shape, feature_shape, task_index
):
    model = RLBenchContactRecoveryAdapter(16, task_count=3, rank=4)
    with pytest.raises(ValueError):
        model(
            torch.randn(2, 16),
            torch.randn(*nominal_shape),
            torch.randn(*feature_shape),
            task_index,
        )


def _load_collector_module():
    path = Path(__file__).parents[1] / "scripts" / "collect_rlbench_contact_recovery_v2.py"
    spec = importlib.util.spec_from_file_location("contact_recovery_collector", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_runtime_module():
    path = Path(__file__).parents[1] / "scripts" / "run_eiwam_rlbench.py"
    spec = importlib.util.spec_from_file_location("eiwam_rlbench_runtime", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_phase_labels_and_route_features_are_runtime_reproducible():
    collector = _load_collector_module()
    qpos = np.ones((100, 8), dtype=np.float32)
    qpos[30:75, -1] = 0.0
    assert collector.manipulation_phase(qpos, 10, 100) == 0
    assert collector.manipulation_phase(qpos, 30, 100) == 1
    assert collector.manipulation_phase(qpos, 50, 100) == 2
    assert collector.manipulation_phase(qpos, 76, 100) == 3
    assert collector.manipulation_phase(qpos, 95, 100) == 4
    features = collector.route_features(
        50,
        100,
        np.asarray([0.03, 0.04, 0.0, 0.0, 0.0, 0.25, 1.0], dtype=np.float32),
        0.0,
        1.0,
        0.025,
    )
    assert features.shape == (6,)
    assert np.isfinite(features).all()
    assert features[-1] == pytest.approx(0.5)
    runtime = _load_runtime_module()
    runtime_features = runtime.learned_contact_recovery_features(
        50.0 / 99.0,
        np.asarray([0.03, 0.04, 0.0, 0.0, 0.0, 0.25, 1.0], dtype=np.float32),
        0.0,
        1.0,
        0.025,
    )
    np.testing.assert_allclose(runtime_features, features)


def test_recovery_adapter_is_tiny():
    model = RLBenchContactRecoveryAdapter(512, task_count=15, rank=16)
    counts = model.parameter_counts()
    assert counts["total"] < 20_000
    assert counts["task_sparse"] < 5_000


def test_temporal_recovery_adapter_emits_bounded_three_step_sequence():
    model = RLBenchContactRecoveryAdapter(
        32,
        task_count=4,
        rank=8,
        recovery_horizon=3,
        max_translation_residual_m=0.04,
        max_rotation_residual_rad=0.15,
    )
    with torch.no_grad():
        model.task_action_up[2].fill_(100.0)
    output = model(
        torch.ones(2, 32),
        torch.zeros(2, 7),
        torch.ones(2, 6),
        torch.tensor([0, 2]),
    )
    sequence = output["continuous_residual_sequence"]
    actions = output["recovery_action_sequence"]
    assert sequence.shape == (2, 3, 6)
    assert actions.shape == (2, 3, 6)
    assert torch.count_nonzero(sequence[0]) == 0
    assert torch.all(sequence[1, :, :3].abs() <= 0.040001)
    assert torch.all(sequence[1, :, 3:].abs() <= 0.150001)
    torch.testing.assert_close(output["continuous_residual"], sequence[:, 0])
    torch.testing.assert_close(actions[:, 0], sequence[:, 0])

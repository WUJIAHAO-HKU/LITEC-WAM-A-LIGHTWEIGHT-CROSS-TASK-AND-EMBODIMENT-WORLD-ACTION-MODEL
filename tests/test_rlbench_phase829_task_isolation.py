from __future__ import annotations

import run_phase829_rlbench_strict_composite_v26_taskisolated as phase829


def _command() -> list[str]:
    return phase829.policy_command("/tmp/frozen_adapter.pt", 65500)


def test_put_contact_dwell_is_task_local() -> None:
    command = _command()
    assert "--trajectory-route-contact-dwells" not in command
    gate = command.index("--trajectory-route-put-preclose-reach-gate")
    assert command[gate + 1] == "0.015"


def test_close_microwave_recovery_is_preserved() -> None:
    command = _command()
    task_flag = command.index("--trajectory-route-alternate-tasks")
    assert command[task_flag + 1] == "close_microwave"
    assert "--trajectory-route-alternate-after" in command
    assert "--trajectory-route-alternate-max-candidates" in command


def test_rejected_cross_task_candidates_are_not_integrated() -> None:
    command = _command()
    assert "--trajectory-route-put-geometry-knn-endpoint" not in command
    assert "--trajectory-route-plug-terminal-extension" not in command

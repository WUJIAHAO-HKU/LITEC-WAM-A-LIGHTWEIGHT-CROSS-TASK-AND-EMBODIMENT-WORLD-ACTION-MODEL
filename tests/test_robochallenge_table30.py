import pytest

from sparseroute_wam.robochallenge_table30 import (
    ARX5_TASKS,
    add_legacy_arx5_camera_aliases,
    resolve_arx5_task,
)


@pytest.mark.parametrize(
    ("prompt", "task"),
    [
        ("Turn on the light switch.", "turn_on_the_light_switch"),
        ("Please hang the cup on the rack", "hang_the_cup"),
        ("Press the button", "press_the_button"),
        ("Wipe the table clean", "wipe_the_table"),
        ("Water the flowers", "water_the_flowers"),
        ("Pick out the green blocks", "pick_out_the_green_blocks"),
        ("Arrange the flowers in the vase", "arrange_flowers"),
        ("请把灯的开关打开", "turn_on_the_light_switch"),
        ("挑选绿块", "pick_out_the_green_blocks"),
        ("插花", "arrange_flowers"),
    ],
)
def test_resolve_arx5_prompt(prompt: str, task: str) -> None:
    assert resolve_arx5_task(prompt) == task
    assert task in ARX5_TASKS


@pytest.mark.parametrize(
    ("prompt", "task"),
    [
        ("Turn on the lamp.", "turn_on_the_light_switch"),
        ("Hang the cup on the rack.", "hang_the_cup"),
        (
            "Press the buttons in the following sequence: pink, blue, green, and then yellow.",
            "press_the_button",
        ),
        ("Wipe the stains off the desk with a rag.", "wipe_the_table"),
        ("Water the potted plants.", "water_the_flowers"),
        (
            "Find all the green blocks and put them into the basket.",
            "pick_out_the_green_blocks",
        ),
        ("Put the 4 flowers into the vase.", "arrange_flowers"),
    ],
)
def test_resolve_exact_manifest_prompt(prompt: str, task: str) -> None:
    assert resolve_arx5_task(prompt) == task


def test_resolve_arx5_prompt_fails_closed() -> None:
    with pytest.raises(ValueError, match="no task prompt"):
        resolve_arx5_task(None)
    with pytest.raises(ValueError, match="exactly one"):
        resolve_arx5_task("move the object")


def test_add_table30_v2_camera_aliases_without_mutating_source() -> None:
    state = {
        "images": {"cam_global": b"g", "cam_arm": b"a", "cam_side": b"s"},
        "action": [0.0] * 7,
    }
    updated = add_legacy_arx5_camera_aliases(state)
    assert updated["images"]["right_hand"] == b"g"
    assert updated["images"]["left_hand"] == b"a"
    assert updated["images"]["high"] == b"s"
    assert "right_hand" not in state["images"]


def test_add_table30_v2_camera_aliases_rejects_missing_view() -> None:
    with pytest.raises(ValueError, match="cam_side"):
        add_legacy_arx5_camera_aliases(
            {"images": {"cam_global": b"g", "cam_arm": b"a"}}
        )

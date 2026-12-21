"""Table30-v2 prompt routing and ARX5 camera-contract helpers."""

from __future__ import annotations

import re
import unicodedata


ARX5_TASKS = (
    "turn_on_the_light_switch",
    "hang_the_cup",
    "press_the_button",
    "wipe_the_table",
    "water_the_flowers",
    "pick_out_the_green_blocks",
    "arrange_flowers",
)

ARX5_PROMPT_ALIASES = {
    "turn_on_the_light_switch": (
        "turn on the light switch",
        "turn on the lamp",
        "switch on the light",
        "打开灯开关",
        "打开电灯开关",
        "灯的开关打开",
    ),
    "hang_the_cup": ("hang the cup", "挂杯子", "悬挂杯子"),
    "press_the_button": ("press the button", "push the button", "按按钮"),
    "wipe_the_table": (
        "wipe the table",
        "wipe the stains off the desk",
        "clean the table",
        "擦桌子",
        "擦拭桌面",
    ),
    "water_the_flowers": (
        "water the flowers",
        "water flowers",
        "water the potted plants",
        "浇花",
    ),
    "pick_out_the_green_blocks": (
        "pick out the green blocks",
        "pick the green blocks",
        "select the green blocks",
        "find all the green blocks",
        "挑选绿块",
        "挑出绿色方块",
    ),
    "arrange_flowers": (
        "arrange the flowers",
        "arrange flowers",
        "place the flowers",
        "put the 4 flowers into the vase",
        "put the four flowers into the vase",
        "插花",
    ),
}

# The old client exposed physical ARX5 views through aliases.  Table30-v2 uses
# the canonical cam_* names.  The model still consumes the same physical views.
ARX5_TABLE30_TO_LEGACY_CAMERA = {
    "cam_global": "right_hand",
    "cam_arm": "left_hand",
    "cam_side": "high",
}


def normalize_prompt(prompt: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(prompt)).casefold()
    normalized = normalized.replace("_", " ").replace("-", " ")
    return " ".join(re.sub(r"[^\w\u4e00-\u9fff]+", " ", normalized).split())


def resolve_arx5_task(prompt: str | None) -> str:
    if prompt is None or not str(prompt).strip():
        raise ValueError("Table30-v2 supplied no task prompt")
    normalized = normalize_prompt(prompt)
    matches = []
    for task, aliases in ARX5_PROMPT_ALIASES.items():
        normalized_aliases = tuple(normalize_prompt(alias) for alias in aliases)
        if normalize_prompt(task) == normalized or any(
            alias in normalized for alias in normalized_aliases
        ):
            matches.append(task)
    if len(matches) != 1:
        raise ValueError(
            f"Table30-v2 prompt must resolve to exactly one ARX5 task; "
            f"matches={matches}, prompt={prompt!r}"
        )
    return matches[0]


def add_legacy_arx5_camera_aliases(state: dict) -> dict:
    """Return a shallow state copy that accepts the official Table30-v2 keys."""
    if not isinstance(state, dict):
        raise TypeError("RoboChallenge state must be a dictionary")
    images = state.get("images")
    if not isinstance(images, dict):
        raise ValueError("RoboChallenge state has no images dictionary")
    updated_images = dict(images)
    for canonical, legacy in ARX5_TABLE30_TO_LEGACY_CAMERA.items():
        if canonical in images:
            updated_images[legacy] = images[canonical]
        elif legacy not in images:
            raise ValueError(
                f"RoboChallenge ARX5 state lacks camera {canonical!r}"
            )
    updated = dict(state)
    updated["images"] = updated_images
    return updated

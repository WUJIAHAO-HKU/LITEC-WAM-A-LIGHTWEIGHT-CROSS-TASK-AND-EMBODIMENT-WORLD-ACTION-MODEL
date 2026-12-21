#!/usr/bin/env python3
"""OpenVLA-style LIBERO evaluation harness for the ControlVLA policy.

Runs inside the LIBERO conda env (py3.8 / torch1.11 / robosuite1.4). It builds
each LIBERO task environment, replays the benchmark's fixed initial states, and
at every step asks the ControlVLA policy server (running in the isaacsim51 env)
for a 7-dim action over TCP. Success rate is computed per task and per suite,
matching the protocol used by OpenVLA / Octo / pi0 LIBERO reports.

The policy is a black box behind `PolicyClient`; any 7-dim-action policy works.
Everything here stays under BenchMark/LIBERO/ and never imports the citrus code.

Example:
    # terminal A (isaacsim51 env): start the policy server
    python policy_server.py --model-dir <libero_controlvla>/checkpoints/best_model

    # terminal B (libero env): run eval
    python run_libero_eval.py --suites libero_spatial --num-trials 50 \
        --video-dir results/videos --results-json results/spatial.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# EGL offscreen rendering on the assigned GPU.
os.environ.setdefault("MUJOCO_GL", "egl")

HERE = Path(__file__).resolve().parent
BRIDGE_DIR = Path(
    os.environ.get(
        "WAM_LIBERO_BRIDGE_DIR",
        "/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval",
    )
).resolve()
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))
from policy_bridge import PolicyClient, PolicyRequestTimeout  # noqa: E402
from episode_rng import (  # noqa: E402
    RNG_CONTRACT_SCHEMA_VERSION,
    seed_environment_rng,
)
from policy_request_contract import RGB_POLICY_CONTRACT_VERSION  # noqa: E402
from rollout_trace import TRACE_SCHEMA_VERSION, TraceWriter  # noqa: E402
from failure_taxonomy import build_failure_taxonomy  # noqa: E402
from g8_strict_completion import G8StrictCompletionTracker  # noqa: E402
from task_phrasing import (  # noqa: E402
    focus_plan_id,
    focus_phases_from_payload,
    phase_target_bodies,
    parse_task,
    runtime_focus_prompt,
)

NESY_DIR = Path("/root/autodl-tmp/果实采摘VLA/Ne-Sy system_260709/nesy")
if str(NESY_DIR) not in sys.path:
    sys.path.insert(0, str(NESY_DIR))
from g8_probe_contract import (  # noqa: E402
    is_isolated_calibration_probe_action,
    is_isolated_calibration_probe_observation_action,
)

imageio = None
benchmark = None
get_libero_path = None
OffScreenRenderEnv = None
parse_spatial_query = None
select_instance = None
spatial_relation_phase_index = None

DEFAULT_DECOMPOSITION = Path(
    "/root/autodl-tmp/果实采摘VLA/Ne-Sy system_260709/nesy/task_decomposition.json"
)


def validate_initial_state_indices(
    initial_state_indices: Sequence[int] | None,
    *,
    num_trials: int,
    num_initial_states: int | None = None,
) -> list[int] | None:
    """Validate an explicit replay order before an environment is started."""
    if initial_state_indices is None:
        return None
    selected = [int(value) for value in initial_state_indices]
    if len(selected) != int(num_trials):
        raise ValueError(
            "explicit initial-state selection must contain one state per trial"
        )
    if len(set(selected)) != len(selected):
        raise ValueError("explicit initial-state selection must not repeat states")
    if any(value < 0 for value in selected):
        raise ValueError("explicit initial-state selection must be non-negative")
    if num_initial_states is not None and any(
        value >= int(num_initial_states) for value in selected
    ):
        raise ValueError(
            "explicit initial-state selection is outside task initial-state range"
        )
    return selected


def should_capture_video(*, local_trial: int, video_limit: int) -> bool:
    """Apply the per-invocation video budget independently of trial offset."""
    return bool(video_limit < 0 or local_trial < video_limit)


def _load_runtime_dependencies() -> None:
    """Import simulator-only dependencies after argparse has handled --help."""
    global imageio, benchmark, get_libero_path, OffScreenRenderEnv
    global parse_spatial_query, select_instance, spatial_relation_phase_index
    if benchmark is not None:
        return
    try:
        import imageio as imageio_module
        from libero.libero import benchmark as benchmark_module
        from libero.libero import get_libero_path as get_libero_path_function
        from libero.libero.envs import OffScreenRenderEnv as render_env_class
        from spatial_solver import (
            parse_spatial_query as parse_spatial_query_function,
            select_instance as select_instance_function,
        )
        from visual_focus import (
            spatial_relation_phase_index as spatial_relation_phase_index_function,
        )
    except ImportError as exc:
        raise RuntimeError(
            "LIBERO evaluation dependencies are unavailable; run evaluation "
            "inside the pinned LIBERO environment"
        ) from exc
    imageio = imageio_module
    benchmark = benchmark_module
    get_libero_path = get_libero_path_function
    OffScreenRenderEnv = render_env_class
    parse_spatial_query = parse_spatial_query_function
    select_instance = select_instance_function
    spatial_relation_phase_index = spatial_relation_phase_index_function


def _write_json_atomic(path: Path, payload: dict) -> None:
    """Keep completed rollout data readable if evaluation is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def _policy_terminal(response: object) -> tuple[bool, str]:
    if not isinstance(response, dict):
        return False, ""
    terminal = response.get("terminal")
    if not isinstance(terminal, dict) or not bool(terminal.get("active", False)):
        return False, ""
    return True, str(terminal.get("reason") or "unspecified_policy_terminal")


def _calibration_probe_observed(
    *,
    current_step: int,
    completed_probe_steps: int,
    required_probe_steps: int,
    completed_observation_steps: int,
    required_observation_steps: int,
    last_probe_action_step: int | None,
) -> bool:
    """Stop only after every required isolated observation frame."""
    return (
        completed_probe_steps >= required_probe_steps
        and completed_observation_steps >= required_observation_steps
        and last_probe_action_step is not None
        and current_step >= last_probe_action_step + required_observation_steps + 1
    )


def _decomposition_subs(decomposition: dict, suite_name: str, task, language: str) -> list[str]:
    suite = decomposition.get("suites", {}).get(suite_name, {})
    stems = {
        str(task.name).replace("_demo", ""),
        Path(str(task.bddl_file)).stem.replace("_demo", ""),
    }
    for stem in stems:
        entry = suite.get(stem)
        if isinstance(entry, dict) and entry.get("sub_instructions"):
            return [str(value) for value in entry["sub_instructions"]]
    return [language]


def _drawer_joint_name(env, drawer_level: str) -> str:
    """Resolve the current task's articulated drawer joint from its level."""
    level = drawer_level.strip().lower()
    if not level:
        return ""
    sim = env.env.sim
    for joint_name in sim.model.joint_names:
        if joint_name and f"_{level}_level" in joint_name.lower():
            return str(joint_name)
    return ""


def _drawer_opened(env, joint_name: str, initial_qpos: float | None) -> bool:
    """Causally detect a drawer that has moved through most of its travel."""
    if not joint_name or initial_qpos is None:
        return False
    sim = env.env.sim
    try:
        joint_id = sim.model.joint_name2id(joint_name)
        qpos_addr = sim.model.get_joint_qpos_addr(joint_name)
        qpos = float(sim.data.qpos[qpos_addr])
        joint_range = np.asarray(sim.model.jnt_range[joint_id], dtype=np.float32)
    except Exception:
        return False
    travel = float(max(abs(joint_range[0] - initial_qpos),
                       abs(joint_range[1] - initial_qpos)))
    return travel > 1e-6 and abs(qpos - initial_qpos) >= 0.90 * travel


def _body_position(env, body_name: str) -> np.ndarray | None:
    """Read a named MuJoCo body's current world position when it exists."""
    if not body_name:
        return None
    try:
        sim = env.env.sim
        return np.asarray(
            sim.data.body_xpos[sim.model.body_name2id(body_name)], dtype=np.float32
        ).copy()
    except Exception:
        return None


def _drawer_body_name(env, drawer_level: str) -> str:
    """Resolve the articulated body associated with an already resolved joint."""
    joint_name = _drawer_joint_name(env, drawer_level)
    if not joint_name:
        return ""
    try:
        sim = env.env.sim
        joint_id = sim.model.joint_name2id(joint_name)
        return str(sim.model.body_id2name(int(sim.model.jnt_bodyid[joint_id])) or "")
    except Exception:
        return ""


def _joint_body_name(env, joint_tokens: tuple[str, ...]) -> str:
    try:
        sim = env.env.sim
        for joint_name in sim.model.joint_names:
            if not joint_name or not all(token in joint_name.lower() for token in joint_tokens):
                continue
            joint_id = sim.model.joint_name2id(joint_name)
            return str(sim.model.body_id2name(int(sim.model.jnt_bodyid[joint_id])) or "")
    except Exception:
        pass
    return ""


def _fixture_joint_name(env, prompt: str) -> str:
    """Resolve the articulated joint controlled by a fixture phase."""
    low = prompt.lower()
    if "drawer" in low:
        level = next((x for x in ("top", "middle", "bottom") if x in low), "")
        return _drawer_joint_name(env, level)
    tokens = ()
    if "stove" in low:
        tokens = ("stove", "button")
    elif "microwave" in low:
        tokens = ("microwave", "microjoint")
    try:
        return next(
            (str(name) for name in env.env.sim.model.joint_names
             if name and tokens and all(token in name.lower() for token in tokens)),
            "",
        )
    except Exception:
        return ""


def _joint_qpos(env, joint_name: str) -> float | None:
    if not joint_name:
        return None
    try:
        sim = env.env.sim
        return float(sim.data.qpos[sim.model.get_joint_qpos_addr(joint_name)])
    except Exception:
        return None


def _body_name_for_prompt(
    env, prompt: str, role: str = "interact", excluded: set[str] | None = None,
) -> str:
    """Best-effort body lookup for a semantic focus prompt."""
    excluded = excluded or set()
    low_prompt = prompt.lower()
    if "drawer" in low_prompt:
        level = next((x for x in ("top", "middle", "bottom") if x in low_prompt), "")
        return _drawer_body_name(env, level)
    if "stove" in low_prompt:
        if role in {"turn_on", "turn_off"}:
            return _joint_body_name(env, ("stove", "button"))
        if role == "place":
            burner = next(
                (str(body) for body in env.env.sim.model.body_names
                 if body and "stove" in body.lower() and "burner" in body.lower()),
                "",
            )
            if burner:
                return burner
    if "microwave" in low_prompt and role in {"open", "close"}:
        return _joint_body_name(env, ("microwave", "microjoint"))
    normalized = prompt.replace("yellow and white", "white yellow").replace(" ", "_").lower()
    aliases = {
        "white_mug": "porcelain_mug",
        "mug": "mug",
        "cream_cheese_box": "cream_cheese",
    }
    normalized = aliases.get(normalized, normalized)
    nouns = [part for part in normalized.split("_") if part not in {
        "the", "a", "an", "left", "right", "top", "bottom", "middle", "of"
    }]
    try:
        candidates = []
        for body_name in env.env.sim.model.body_names:
            if not body_name:
                continue
            if str(body_name) in excluded:
                continue
            low = body_name.lower()
            score = sum(noun in low for noun in nouns)
            if score:
                candidates.append((score, str(body_name)))
        if not candidates:
            return ""
        max_score = max(score for score, _body in candidates)
        matches = [body for score, body in candidates if score == max_score]
        mains = [body for body in matches if body.endswith("_main")]
        matches = mains or matches
        if "left" in prompt.lower() or "right" in prompt.lower():
            axis_values = [
                float(env.env.sim.data.body_xpos[env.env.sim.model.body_name2id(body)][1])
                for body in matches
            ]
            # In this benchmark layout the task's left plate has negative world y.
            selected = int(np.argmin(axis_values)) if "left" in prompt.lower() \
                else int(np.argmax(axis_values))
            return matches[selected]
        if role == "grasp" and len(matches) > 1:
            grip_site = env.env.sim.model.site_name2id("gripper0_grip_site")
            gripper_pos = np.asarray(env.env.sim.data.site_xpos[grip_site])
            return min(
                matches,
                key=lambda body: float(np.linalg.norm(
                    env.env.sim.data.body_xpos[env.env.sim.model.body_name2id(body)]
                    - gripper_pos
                )),
            )
        return matches[0]
    except Exception:
        pass
    return ""


def _body_geom_ids(sim, body_name: str) -> list[int]:
    try:
        body_id = sim.model.body_name2id(body_name)
        assigned = [
            geom_id for geom_id in range(sim.model.ngeom)
            if int(sim.model.geom_bodyid[geom_id]) == int(body_id)
        ]
        if assigned:
            return assigned
    except Exception:
        pass
    base = body_name[:-len("_main")] if body_name.endswith("_main") else body_name
    return [
        geom_id for geom_id in range(sim.model.ngeom)
        if (sim.model.geom_id2name(geom_id) or "").find(base) >= 0
    ]


def _body_image_geometry(
    env, body_name: str, image_size: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return a body centroid and xyxy box in stored agent-view coordinates."""
    try:
        sim = env.env.sim
        seg = sim.render(
            width=image_size,
            height=image_size,
            camera_name="agentview",
            segmentation=True,
        )
        geom_seg = seg[:, :, 1] if seg.ndim == 3 else seg
        ids = _body_geom_ids(sim, body_name)
        ys, xs = np.nonzero(np.isin(geom_seg, ids))
        if xs.size == 0:
            return None
        # Stored agentview_image is vertically flipped relative to MuJoCo render.
        center = np.asarray([
            float(xs.mean() / max(image_size, 1)),
            float(((image_size - 1) - ys.mean()) / max(image_size, 1)),
        ], dtype=np.float32)
        stored_ys = (image_size - 1) - ys
        box = np.asarray([
            float(xs.min() / max(image_size, 1)),
            float(stored_ys.min() / max(image_size, 1)),
            float((xs.max() + 1) / max(image_size, 1)),
            float((stored_ys.max() + 1) / max(image_size, 1)),
        ], dtype=np.float32)
        return center, box
    except Exception:
        return None


def _body_image_center(env, body_name: str, image_size: int) -> np.ndarray | None:
    geometry = _body_image_geometry(env, body_name, image_size)
    return geometry[0] if geometry is not None else None


def _capture_agentview_video_frame(env, image_size: int) -> np.ndarray:
    """Render a display-only RGB frame without changing the policy observation."""
    frame = env.env.sim.render(
        width=int(image_size),
        height=int(image_size),
        camera_name="agentview",
        depth=False,
    )
    # MuJoCo renders bottom-up; LIBERO's stored agentview observation is top-down.
    return np.ascontiguousarray(frame[::-1], dtype=np.uint8)


def _spatial_source_body(
    env,
    instruction: str,
    source_prompt: str,
    image_size: int,
) -> str:
    """Resolve the simulator-oracle source with the same geometry as vision."""
    if parse_spatial_query is None or select_instance is None:
        _load_runtime_dependencies()
    query = parse_spatial_query(instruction)
    if not query.has_relation():
        return ""
    try:
        sim = env.env.sim
        target_tokens = [
            token for token in query.target_class.replace("yellow and white", "white yellow").split()
            if token not in {"the", "a", "an"}
        ]
        prompt_tokens = [
            token for token in source_prompt.replace("yellow and white", "white yellow").split()
            if token not in {"the", "a", "an"}
        ]
        tokens = target_tokens or prompt_tokens
        candidates = [
            str(body) for body in sim.model.body_names
            if body and str(body).endswith("_main")
            and all(token in str(body).lower() for token in tokens)
        ]
        candidate_pairs = [
            (body, _body_image_geometry(env, body, image_size)) for body in candidates
        ]
        candidate_pairs = [(body, geometry) for body, geometry in candidate_pairs if geometry is not None]
        if not candidate_pairs:
            return ""
        references: dict[str, list[np.ndarray]] = {}
        reference_boxes: dict[str, list[np.ndarray]] = {}
        for reference in query.references:
            ref_body = _body_name_for_prompt(env, reference, "interact")
            geometry = _body_image_geometry(env, ref_body, image_size) if ref_body else None
            if geometry is not None:
                references[reference] = [geometry[0]]
                reference_boxes[reference] = [geometry[1]]
        required_references = 2 if query.relation == "between" else (
            0 if query.relation == "table_center" else 1
        )
        if len(references) < required_references:
            return ""
        selected, _score = select_instance(
            query,
            [geometry[0] for _body, geometry in candidate_pairs],
            reference_xys=references or None,
            reference_boxes=reference_boxes or None,
        )
        return candidate_pairs[selected][0] if 0 <= selected < len(candidate_pairs) else ""
    except Exception:
        return ""


def _fixture_state(
    env, prompt: str, role: str,
) -> bool:
    """Whether the current fixture phase has reached its requested state."""
    low = prompt.lower()
    try:
        if "stove" in low:
            object_name = next(
                (str(name) for name in env.env.objects_dict
                 if "stove" in str(name).lower()),
                "",
            )
            state = env.env.object_states_dict.get(object_name)
            if state is not None and role in {"turn_on", "turn_off"}:
                return bool(state.turn_on() if role == "turn_on" else state.turn_off())
        if role in {"open", "close"}:
            if "microwave" in low:
                object_name = next(
                    (str(name) for name in env.env.objects_dict
                     if "microwave" in str(name).lower()),
                    "",
                )
                state = env.env.object_states_dict.get(object_name)
            elif "drawer" in low:
                level = next(
                    (name for name in ("top", "middle", "bottom") if name in low),
                    "",
                )
                state = next(
                    (value for name, value in env.env.object_sites_dict.items()
                     if level in str(name).lower() and "region" in str(name).lower()
                     and "cabinet" in str(name).lower()),
                    None,
                )
            else:
                state = None
            if state is not None:
                return bool(state.is_open() if role == "open" else state.is_close())
    except Exception:
        return False
    return False


def _body_contact_truth(env, body_name: str) -> bool:
    """Return simulator contact between the target body and either gripper."""
    if not body_name:
        return False
    sim = env.env.sim
    try:
        target_body_id = int(sim.model.body_name2id(body_name))
    except Exception:
        return False
    target_body_ids = {target_body_id}
    changed = True
    while changed:
        changed = False
        for candidate_id in range(int(getattr(sim.model, "nbody", 0))):
            if candidate_id in target_body_ids:
                continue
            if int(sim.model.body_parentid[candidate_id]) in target_body_ids:
                target_body_ids.add(candidate_id)
                changed = True
    hand_tokens = ("gripper", "finger", "hand")
    for index in range(int(getattr(sim.data, "ncon", 0))):
        try:
            contact = sim.data.contact[index]
            body_a = int(sim.model.geom_bodyid[int(contact.geom1)])
            body_b = int(sim.model.geom_bodyid[int(contact.geom2)])
            target_matches_a = body_a in target_body_ids
            target_matches_b = body_b in target_body_ids
            if not target_matches_a and not target_matches_b:
                continue
            other = body_b if target_matches_a else body_a
            other_name = str(sim.model.body_id2name(other) or "").lower()
            if any(token in other_name for token in hand_tokens):
                return True
        except Exception:
            continue
    return False


def _mechanism_joint_position(
    env, body_name: str,
) -> tuple[str, float | None]:
    """Resolve a scalar slide/hinge joint belonging to a fixture body."""
    if not body_name:
        return "", None
    sim = env.env.sim
    candidate_ids: list[int] = []
    try:
        body_id = int(sim.model.body_name2id(body_name))
        first = int(sim.model.body_jntadr[body_id])
        count = int(sim.model.body_jntnum[body_id])
        candidate_ids.extend(range(first, first + count))
    except Exception:
        body_id = -1
    if not candidate_ids:
        body_tokens = [
            token for token in body_name.lower().replace("_main", "").split("_")
            if token not in {"main", "body"}
        ]
        for joint_id in range(int(getattr(sim.model, "njnt", 0))):
            name = str(sim.model.joint_id2name(joint_id) or "").lower()
            if body_tokens and all(token in name for token in body_tokens):
                candidate_ids.append(joint_id)
    for joint_id in candidate_ids:
        try:
            # MuJoCo free/ball joints are poses, not a scalar mechanism state.
            if int(sim.model.jnt_type[joint_id]) not in {2, 3}:
                continue
            name = str(sim.model.joint_id2name(joint_id) or "")
            address = sim.model.get_joint_qpos_addr(name)
            if isinstance(address, tuple):
                continue
            return name, float(sim.data.qpos[int(address)])
        except Exception:
            continue
    return "", None


def _body_visible(env, body_name: str, image_size: int) -> bool:
    return bool(body_name and _body_image_geometry(env, body_name, image_size) is not None)


def _phase_target_payload(
    env,
    focus_phases,
    phase_bodies: list[str],
    eef_position: np.ndarray | None = None,
) -> list[dict]:
    """Build per-phase geometry, mechanism state, and optional affordance truth."""
    payload = []
    body_pairs = phase_target_bodies(focus_phases, phase_bodies)
    for phase, focus_body, (target_body, dest_body) in zip(
        focus_phases, phase_bodies, body_pairs
    ):
        target_pos = _body_position(env, target_body)
        dest_pos = _body_position(env, dest_body)
        interaction_body = dest_body if phase.role == "place" else focus_body
        interaction_pos = _body_position(env, interaction_body)
        joint_name, mechanism_position = _mechanism_joint_position(
            env, focus_body
        )
        phase_payload = {
            "role": phase.role,
            "target_body": target_body,
            "dest_body": dest_body,
            "focus_body": focus_body,
            "interaction_body": interaction_body,
            "target_pos": target_pos.astype(float).tolist() if target_pos is not None else None,
            "dest_pos": dest_pos.astype(float).tolist() if dest_pos is not None else None,
            "interaction_pos": (
                interaction_pos.astype(float).tolist()
                if interaction_pos is not None else None
            ),
            "mechanism_joint": joint_name or None,
            "mechanism_position": mechanism_position,
        }
        if eef_position is not None:
            # Import only inside the simulator path so --help remains usable
            # without LIBERO / robosuite.
            from affordance_schema import affordance_to_vector
            from generate_symbolic_state import extract_affordance_truth

            record = extract_affordance_truth(
                env.env.sim,
                phase.operator,
                interaction_body,
                eef_position,
                joint_hint=joint_name or None,
            )
            center = np.asarray(
                record.get("center_xyz", []), dtype=np.float32
            ).reshape(-1)
            if (
                bool(record.get("center_known", False))
                and center.size >= 3
                and np.isfinite(center[:3]).all()
            ):
                phase_payload["interaction_pos"] = center[:3].astype(
                    float
                ).tolist()
            phase_payload["affordance"] = record
            phase_payload["affordance_feature"] = (
                affordance_to_vector(record).astype(float).tolist()
            )
        payload.append(phase_payload)
    return payload


def _known_affordance_direction(
    phase_target: dict | None,
    field: str,
) -> np.ndarray | None:
    """Return a finite unit direction from evaluator-side affordance truth."""
    if not isinstance(phase_target, dict):
        return None
    affordance = phase_target.get("affordance")
    if not isinstance(affordance, dict) or not bool(
        affordance.get(f"{field}_known", False)
    ):
        return None
    vector = np.asarray(affordance.get(field, []), dtype=np.float32).reshape(-1)
    if vector.size < 3 or not np.isfinite(vector[:3]).all():
        return None
    norm = float(np.linalg.norm(vector[:3]))
    if norm <= 1e-8:
        return None
    return vector[:3] / norm


SUITE_TO_BENCHMARK = {
    "libero_spatial": "libero_spatial",
    "libero_object": "libero_object",
    "libero_goal": "libero_goal",
    "libero_10": "libero_10",
    "libero_90": "libero_90",
}

# Registry-routed profiles can raise approach to 100 steps. Across the four
# skill states this permits 240 steps and two retries: 240 * (2 + 1) + 1.
# Keep default NeSy evaluations above that 721-frame contract instead of
# rejecting a valid rollout before its first action.
NESY_MINIMUM_ROLLOUT_STEPS = 721
DEFAULT_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 601,
    "libero_goal": 601,
    "libero_10": 520,
    "libero_90": 400,
}


def evaluation_max_steps(
    suite_name: str,
    *,
    nesy: bool,
    requested_max_steps: int | None,
) -> int:
    """Select a default that cannot truncate the registered NeSy contract."""
    if requested_max_steps is not None:
        return int(requested_max_steps)
    suite_default = int(DEFAULT_MAX_STEPS.get(suite_name, 300))
    return max(
        suite_default,
        NESY_MINIMUM_ROLLOUT_STEPS if nesy else suite_default,
    )


def _relative_artifact_path(path: Path, base: Path | None) -> str:
    """Return a portable artifact path relative to the result JSON when possible."""
    if base is None:
        return str(path)
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return Path(os.path.relpath(path.resolve(), base.resolve())).as_posix()


def _dagger_oracle_action(
    env,
    phase,
    active_truth: dict,
    ee_pose: np.ndarray,
    gripper_qpos: np.ndarray,
    controllers: dict[str, object],
) -> tuple[np.ndarray, dict]:
    """Query a sim-truth teacher without exposing truth to the policy."""
    from oracle_operator_controller import (
        ControllerConfig,
        SimTruthObservation,
        SimTruthOperatorController,
        _body_position as oracle_body_position,
        _joint_origin_world,
        _physical_opening,
        _prismatic_contact_position,
        _prismatic_truth,
        _revolute_contact_position,
    )

    operator = phase.operator.to_payload()
    operator_id = str(operator["operator_id"])
    if operator["operator_type"] in {"grasp_transport", "place"}:
        mode = "pick_place"
    elif operator["mechanism_type"] == "prismatic":
        mode = "prismatic"
    elif operator["mechanism_type"] in {"revolute", "switch"}:
        mode = "revolute"
    else:
        raise ValueError(f"unsupported DAgger operator {operator}")
    controller = controllers.get(operator_id)
    if controller is None:
        controller = SimTruthOperatorController(mode, ControllerConfig())
        if operator["operator_type"] == "place":
            controller.phase = "place"
        controllers[operator_id] = controller
    joint_name = str(active_truth.get("mechanism_joint") or "")
    joint_qpos, joint_axis, joint_target, joint_body = _prismatic_truth(
        env,
        joint_name,
        None,
    )
    joint_origin = (
        _joint_origin_world(env, joint_name)
        if mode == "revolute"
        else None
    )
    revolute_contact = (
        _revolute_contact_position(
            env,
            joint_name,
            joint_origin,
            joint_axis,
        )
        if mode == "revolute"
        else None
    )
    prismatic_contact = (
        _prismatic_contact_position(
            env,
            joint_name,
            joint_axis,
            joint_qpos,
            joint_target,
        )
        if mode == "prismatic"
        else None
    )
    mechanism_reach = None
    if revolute_contact is not None:
        mechanism_reach = np.asarray(revolute_contact, dtype=np.float64)
    elif prismatic_contact is not None:
        mechanism_reach = (
            np.asarray(prismatic_contact, dtype=np.float64)
            + np.asarray(
                controller.config.prismatic_reach_offset,
                dtype=np.float64,
            )
        )
    target_body = str(active_truth.get("target_body") or "")
    destination_body = str(active_truth.get("dest_body") or target_body)
    interaction_body = str(
        active_truth.get("interaction_body") or target_body
    )
    truth = SimTruthObservation(
        ee_pos=np.asarray(ee_pose[:3], dtype=np.float64),
        gripper_opening=_physical_opening(
            {
                "robot0_gripper_qpos": np.asarray(
                    gripper_qpos,
                    dtype=np.float32,
                )
            }
        ),
        ee_quat=np.asarray(ee_pose[3:7], dtype=np.float64),
        object_pos=(
            oracle_body_position(env, target_body)
            if mode == "pick_place"
            else None
        ),
        destination_pos=(
            oracle_body_position(env, destination_body)
            if mode == "pick_place"
            else None
        ),
        hook_pos=(
            revolute_contact
            if mode == "revolute"
            else prismatic_contact
            if prismatic_contact is not None
            else oracle_body_position(env, interaction_body or joint_body)
            if mode == "prismatic"
            else None
        ),
        prismatic_qpos=joint_qpos,
        prismatic_axis_world=joint_axis,
        prismatic_target_qpos=joint_target,
        joint_origin_world=joint_origin,
        mechanism_reach_pos=mechanism_reach,
    )
    decision = controller.act(truth)
    target_error = (
        float(np.linalg.norm(truth.ee_pos - decision.target_position))
        if decision.target_position is not None
        else None
    )
    return decision.action.astype(np.float32), {
        "controller_phase": decision.phase,
        "transition": decision.transition,
        "controller_terminal": decision.terminal_reason,
        "target_error_m": target_error,
        "operator": operator,
        "mode": mode,
        "target_body": target_body,
        "destination_body": destination_body,
        "interaction_body": interaction_body,
    }


def _write_dagger_episode(
    output_root: Path,
    *,
    suite_name: str,
    task_id: int,
    task_name: str,
    language: str,
    trial_id: int,
    initial_state_index: int,
    samples: list[dict],
) -> str | None:
    if not samples:
        return None
    from recovery_data import write_episode_atomic

    identifier = (
        f"{suite_name}__task_{task_id:03d}__trial_{trial_id:04d}"
        f"__state_{initial_state_index:04d}__dagger"
    )
    episode = output_root / "episodes" / identifier
    labels = []
    for index, sample in enumerate(samples):
        teacher = sample["teacher"]
        labels.append(
            {
                "step": index,
                "operator_id": teacher["operator"]["operator_id"],
                "operator_phase": sample["phase_name"],
                "controller_phase": teacher["controller_phase"],
                "transition": teacher["transition"],
                "target_error_m": teacher["target_error_m"],
                "reward": 0.0,
                "bddl_success": False,
                "environment_done": False,
                "controller_terminal": teacher["controller_terminal"],
                "action_source": "policy_in_loop_sim_truth_teacher",
                "sim_truth_used": True,
                "dagger_supervision": True,
                "contact_band": bool(sample.get("contact_band", False)),
                "perception_valid": True,
                "perturbation": "policy_state",
                "policy_action": np.asarray(
                    sample["policy_action"],
                    dtype=np.float32,
                ).astype(float).tolist(),
                "teacher_action": np.asarray(
                    sample["teacher_action"],
                    dtype=np.float32,
                ).astype(float).tolist(),
                "teacher_residual": (
                    np.asarray(
                        sample["teacher_action"],
                        dtype=np.float32,
                    )
                    - np.asarray(
                        sample["policy_action"],
                        dtype=np.float32,
                    )
                ).astype(float).tolist(),
                "identity": sample["identity"],
                "progress_event": "recovery_in_progress",
                "training_eligible": False,
            }
        )
    first_teacher = samples[0]["teacher"]
    metadata = {
        "schema": "libero-recovery-episode",
        "version": 1,
        "stage": "raw_recovery",
        "training_eligible": False,
        "training_blocker": (
            "symbolic, affordance, and identity sidecars require conversion"
        ),
        "collection_mode": "policy_in_loop_dagger",
        "formal_dagger": True,
        "dagger_supervision": True,
        "suite": suite_name,
        "task_id": int(task_id),
        "task_name": task_name,
        "task_language": language,
        "demo": f"trial_{trial_id}",
        "seed": int(initial_state_index),
        "operator_schema": first_teacher["operator"],
        "oracle_grounding": {
            "mode": first_teacher["mode"],
            "target_body": first_teacher["target_body"],
            "destination_body": first_teacher["destination_body"],
            "interaction_body": first_teacher["interaction_body"],
        },
        "steps": len(samples),
        "bddl_success": False,
        "terminal_reason": "policy_state_dagger_labels",
        "sidecars": {
            "rgb": {"present": True},
            "objects": {
                "present": True,
                "source": "sim_truth_body_mask",
                "focus_body": first_teacher["interaction_body"],
            },
            "progress_labels": {"present": True, "sim_truth": True},
        },
    }
    write_episode_atomic(
        episode,
        np.asarray([sample["teacher_action"] for sample in samples]),
        np.asarray([sample["qpos"] for sample in samples]),
        np.asarray([sample["ee_pose"] for sample in samples]),
        labels,
        metadata,
        head_images=[sample["head_image"] for sample in samples],
        wrist_images=[sample["wrist_image"] for sample in samples],
        target_masks=[sample["target_mask"] for sample in samples],
    )
    return str(episode)


def _dagger_contact_sample_allowed(
    teacher: dict,
    response: dict,
    *,
    minimum_error: float,
    maximum_error: float,
) -> bool:
    target_error = teacher.get("target_error_m")
    teacher_phase = str(teacher.get("controller_phase", ""))
    in_contact_band = bool(
        (
            isinstance(target_error, (int, float))
            and float(minimum_error)
            <= float(target_error)
            <= float(maximum_error)
        )
        or "actuate" in teacher_phase
        or "contact" in teacher_phase
    )
    return bool(
        in_contact_band
        and _dagger_identity_sample_allowed(response)
    )


def _dagger_identity_sample_allowed(response: dict) -> bool:
    skill_state = str(
        response.get("skill_state")
        or (
            response.get("skill", {}).get("state")
            if isinstance(response.get("skill"), dict)
            else ""
        )
    )
    focus_selection = str(response.get("focus_selection", ""))
    identity_verified = bool(
        not bool(response.get("object_missing", True))
        and not any(
            token in focus_selection
            for token in (
                "missing",
                "rejected",
                "unverified",
                "error",
            )
        )
    )
    return bool(
        identity_verified
        and skill_state
        in {
            "ApproachAffordance",
            "EstablishInteraction",
            "ActuateUnderConstraint",
        }
    )


def run_task(
    client: PolicyClient,
    task_suite,
    suite_name: str,
    task_id: int,
    num_trials: int,
    max_steps: int,
    img_size: int,
    video_dir: Path | None,
    observation_snapshot_dir: Path | None,
    observation_snapshot_steps: set[int],
    use_wrist: bool,
    nesy: bool = False,
    decomposition: dict | None = None,
    artifact_base: Path | None = None,
    trace_dir: Path | None = None,
    video_limit: int = 3,
    video_img_size: int = 0,
    debug_oracle_object: bool = False,
    policy_seed: int = 0,
    trial_offset: int = 0,
    initial_state_indices: Sequence[int] | None = None,
    dagger_output: Path | None = None,
    dagger_contact_min: float = 0.025,
    dagger_contact_max: float = 0.08,
    require_g8_strict_completion: bool = False,
    g8_post_success_observation_steps: int = 48,
    allow_truncated_nesy_contract: bool = False,
    stop_after_calibration_probe: bool = False,
    calibration_probe_steps: int = 1,
    calibration_probe_observation_steps: int = 1,
    on_trial_complete=None,
    on_policy_action=None,
) -> dict:
    _load_runtime_dependencies()
    task = task_suite.get_task(task_id)
    task_bddl = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    language = task.language
    targets = parse_task(language)
    strict_g8_completion = bool(
        require_g8_strict_completion
        and nesy
        and suite_name == "libero_goal"
        and int(task_id) == 8
    )
    subs = _decomposition_subs(decomposition or {}, suite_name, task, language)
    local_focus_phases = targets.focus_phases(subs)
    source_prompt = targets.source or language

    env = OffScreenRenderEnv(
        bddl_file_name=task_bddl,
        camera_heights=img_size,
        camera_widths=img_size,
    )
    init_states = task_suite.get_task_init_states(task_id)
    n_init = init_states.shape[0]
    selected_initial_states = validate_initial_state_indices(
        initial_state_indices,
        num_trials=num_trials,
        num_initial_states=n_init,
    )

    successes = 0
    trial_records = []
    for local_trial in range(num_trials):
        trial = int(trial_offset) + local_trial
        trial_started_at = datetime.now(timezone.utc)
        trial_started = time.perf_counter()
        initial_state_index = (
            selected_initial_states[local_trial]
            if selected_initial_states is not None
            else trial % n_init
        )
        trial_policy_seed = (
            int(policy_seed)
            + int(task_id) * 100_000
            + int(initial_state_index)
        )
        # Fixed initial states do not seed simulator or process RNGs. Apply one
        # episode contract before reset so rendering and physics are replayable.
        rng_contract = seed_environment_rng(env, trial_policy_seed)
        env.reset()
        # The NeSy server owns the authoritative plan. This also makes a
        # cache-miss plan available to the harness before it resolves bodies.
        reset_reply = client.reset(
            instruction=language,
            seed=trial_policy_seed if nesy else None,
        )
        if nesy:
            try:
                focus_phases = focus_phases_from_payload(reset_reply.get("focus_plan"))
                active_plan_id = str(reset_reply.get("focus_plan_id", ""))
                if not active_plan_id or active_plan_id != focus_plan_id(reset_reply["focus_plan"]):
                    raise ValueError("missing or invalid focus_plan_id")
                minimum_rollout_steps = int(
                    reset_reply.get("minimum_rollout_steps", 0)
                )
                if minimum_rollout_steps <= 0:
                    raise ValueError("missing minimum_rollout_steps")
                if (
                    int(max_steps) < minimum_rollout_steps
                    and not allow_truncated_nesy_contract
                ):
                    raise ValueError(
                        f"max_steps={max_steps} truncates the policy retry "
                        f"contract ({minimum_rollout_steps})"
                    )
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    "NeSy policy returned an invalid focus/budget contract "
                    f"for {language!r}: {exc}"
                ) from exc
        else:
            focus_phases = local_focus_phases
            active_plan_id = ""
        obs = env.set_init_state(init_states[initial_state_index])

        # settle physics (same as the LIBERO reference eval)
        for _ in range(5):
            obs, _, _, _ = env.step([0.0] * 7)

        frames = []
        done = False
        external_bddl_success = False
        strict_completion = (
            G8StrictCompletionTracker() if strict_g8_completion else None
        )
        strict_termination_deferred_steps = 0
        terminal_reason = "max_steps"
        policy_terminal_active = False
        policy_terminal_reason = ""
        completed_calibration_probe_steps = 0
        completed_calibration_probe_observation_steps = 0
        calibration_probe_last_action_step: int | None = None
        steps = 0
        cumulative_ee_displacement = 0.0
        contact_hold_steps = 0
        gripper_close_command_step = -1
        prompt = source_prompt
        phase_events = []
        # Causal phase tracking mirrors the conversion schedule. For drawer
        # transfers the focus is drawer -> bowl -> drawer; normal transfers are
        # source -> destination. The drawer transition uses measured joint state
        # instead of predicting it from a gripper command.
        grasped = False
        drawer_open = False
        drawer_joint = _drawer_joint_name(env, targets.drawer_level) \
            if targets.is_drawer_transfer() else ""
        drawer_body = _drawer_body_name(env, targets.drawer_level) \
            if targets.is_drawer_transfer() else ""
        phase_idx = 0
        phase_bodies = []
        used_grasp_bodies: set[str] = set()
        spatial_query = parse_spatial_query(language) if nesy else None
        spatial_phase_idx = spatial_relation_phase_index(focus_phases, spatial_query)
        spatial_source = _spatial_source_body(
            env, language, targets.source or source_prompt, img_size,
        ) if spatial_phase_idx is not None else ""
        for phase_index, phase in enumerate(focus_phases):
            body_prompt = runtime_focus_prompt(phase.prompt, phase.role)
            if phase_index == spatial_phase_idx and spatial_source:
                phase_body = spatial_source
            else:
                phase_body = _body_name_for_prompt(
                    env, body_prompt, phase.role,
                    used_grasp_bodies if phase.role == "grasp" else None,
                )
            phase_bodies.append(phase_body)
            if phase.role == "grasp" and phase_body:
                used_grasp_bodies.add(phase_body)
        if nesy and any(not body for body in phase_bodies):
            unresolved = [
                phase.prompt for phase, body in zip(focus_phases, phase_bodies) if not body
            ]
            raise RuntimeError(f"cannot resolve focus bodies for {language!r}: {unresolved}")
        source_body = next(
            (body for phase, body in zip(focus_phases, phase_bodies)
             if phase.role == "grasp" and body),
            _body_name_for_prompt(env, targets.source or source_prompt, "grasp"),
        )
        drawer_initial_qpos = None
        if drawer_joint:
            try:
                drawer_initial_qpos = float(
                    env.env.sim.data.qpos[env.env.sim.model.get_joint_qpos_addr(drawer_joint)]
                )
            except Exception:
                drawer_joint = ""
        # Policy-in-loop DAgger uses the same local task decomposition as the
        # base WAM policy.  Simulator truth remains local to the teacher and is
        # never added to the policy request.
        phase_baselines = (
            _phase_target_payload(env, focus_phases, phase_bodies)
            if (nesy or dagger_output is not None) and focus_phases
            else []
        )
        dagger_samples: list[dict] = []
        dagger_controllers: dict[str, object] = {}
        dagger_previous_opening: float | None = None
        trace_writer = None
        if trace_dir is not None:
            trace_stem = (
                trace_dir / suite_name / f"task_{task_id:02d}" /
                f"trial_{trial:04d}"
            )
            trace_writer = TraceWriter(trace_stem, metadata={
                "suite": suite_name,
                "task_id": int(task_id),
                "task_name": str(task.name),
                "trial_id": int(trial),
                "initial_state_index": int(initial_state_index),
                "language": str(language),
                "nesy": bool(nesy),
                "image_size": int(img_size),
                "use_wrist": bool(use_wrist),
                "policy_seed": trial_policy_seed if nesy else None,
                "rng_contract": rng_contract,
                "policy_rng_contract": reset_reply.get("rng_contract")
                if nesy else None,
            })
        for _ in range(max_steps):
            # SparseRoute-WAM was trained on the raw LIBERO HDF5 orientation.
            focus = np.ascontiguousarray(obs["agentview_image"], dtype=np.uint8)
            video_frame = None
            if (
                video_dir is not None
                and int(video_img_size) > 0
                and should_capture_video(
                    local_trial=local_trial,
                    video_limit=video_limit,
                )
            ):
                video_frame = _capture_agentview_video_frame(env, video_img_size)
            wrist = None
            if use_wrist and "robot0_eye_in_hand_image" in obs:
                wrist = np.ascontiguousarray(
                    obs["robot0_eye_in_hand_image"], dtype=np.uint8)
            if (
                observation_snapshot_dir is not None
                and steps in observation_snapshot_steps
            ):
                # Diagnostics only: preserve the exact policy observations for
                # selected steps without exposing simulator state to the policy.
                snapshot_dir = (
                    observation_snapshot_dir
                    / suite_name
                    / f"task_{task_id:02d}"
                    / f"trial_{trial:04d}"
                )
                snapshot_dir.mkdir(parents=True, exist_ok=True)
                imageio.imwrite(
                    snapshot_dir / f"step_{steps:04d}_head.png", focus
                )
                if wrist is not None:
                    imageio.imwrite(
                        snapshot_dir / f"step_{steps:04d}_wrist.png", wrist
                    )
            joint = np.asarray(obs.get("robot0_joint_pos", np.zeros(7)), dtype=np.float32)
            gripper_qpos = np.asarray(
                obs.get("robot0_gripper_qpos", [0.0, 0.0]), dtype=np.float32
            ).reshape(-1)
            # The base policy consumes a scalar opening. Preserve that contract
            # while sending the two finger positions separately to NeSy, whose
            # physical grasp predicate requires their separation.
            grip = float(np.mean(gripper_qpos))
            ee_pos = np.asarray(obs.get("robot0_eef_pos", np.zeros(3)), dtype=np.float32)
            ee_quat = np.asarray(obs.get("robot0_eef_quat", [0, 0, 0, 1]), dtype=np.float32)
            ee_pose = np.concatenate([ee_pos, ee_quat])

            if nesy and focus_phases:
                phase_idx = min(phase_idx, len(focus_phases) - 1)
                prompt = focus_phases[phase_idx].prompt or source_prompt
            elif targets.is_drawer_transfer():
                if grasped:
                    phase_idx = 2
                elif drawer_open:
                    phase_idx = 1
                else:
                    phase_idx = 0
                prompt = targets.prompt_for_phase_index(phase_idx) or source_prompt
            else:
                phase = "place" if (grasped and targets.is_pick_and_place()) else "reach"
                prompt = targets.prompt_for_phase(phase) or source_prompt
            phase_targets = None
            if (nesy or dagger_output is not None) and focus_phases:
                current_role = focus_phases[phase_idx].role
                current_body = phase_bodies[phase_idx]
                phase_targets = _phase_target_payload(
                    env, focus_phases, phase_bodies, eef_position=ee_pos,
                )
                target_pos = phase_targets[phase_idx]["target_pos"]
                dest_pos = phase_targets[phase_idx]["dest_pos"]
                fixture_activated = _fixture_state(
                    env, current_body and prompt or "", current_role,
                )
            elif targets.is_drawer_transfer():
                target_pos = _body_position(
                    env, drawer_body if not drawer_open else source_body
                )
                dest_pos = _body_position(env, drawer_body)
            else:
                target_pos = _body_position(env, source_body)
                dest_pos = None
                fixture_activated = False
            source_pos = _body_position(env, source_body)
            contact_truth = None
            geometry_consistent = None
            target_visible = None
            dest_visible = None
            mechanism_position = None
            state_progressed = None
            desired_state_observed = None
            oracle_object_prior_xy = None
            if nesy and phase_targets:
                active_truth = phase_targets[phase_idx]
                target_body = str(active_truth.get("target_body") or "")
                dest_body = str(active_truth.get("dest_body") or "")
                contact_truth = _body_contact_truth(env, target_body)
                target_visible = _body_visible(env, target_body, img_size)
                dest_visible = _body_visible(env, dest_body, img_size)
                mechanism_position = active_truth.get("mechanism_position")
                target_point = _body_position(env, target_body)
                baseline = phase_baselines[phase_idx]
                baseline_target = baseline.get("target_pos")
                target_progress = 0.0
                if target_point is not None and baseline_target is not None:
                    target_progress = float(
                        np.linalg.norm(
                            target_point
                            - np.asarray(baseline_target, dtype=np.float32)
                        )
                    )
                baseline_mechanism = baseline.get("mechanism_position")
                mechanism_progress = 0.0
                if (
                    mechanism_position is not None
                    and baseline_mechanism is not None
                ):
                    mechanism_progress = abs(
                        float(mechanism_position) - float(baseline_mechanism)
                    )
                state_progressed = (
                    max(target_progress, mechanism_progress) >= 0.003
                )
                geometry_consistent = bool(
                    contact_truth
                    or (
                        target_point is not None
                        and float(np.linalg.norm(ee_pos - target_point)) <= 0.025
                    )
                )
                try:
                    task_success_truth = bool(env.check_success())
                except Exception:
                    task_success_truth = False
                desired_state_observed = bool(
                    fixture_activated or task_success_truth
                )
                if debug_oracle_object:
                    oracle_object_prior_xy = _body_image_center(
                        env,
                        str(active_truth.get("interaction_body") or ""),
                        img_size,
                    )
            action = client.act(
                focus, joint, grip, ee_pose, language, wrist_image=wrist,
                target_pos=None if nesy and not debug_oracle_object else target_pos,
                dest_pos=None if nesy and not debug_oracle_object else dest_pos,
                drawer_open=(
                    None if nesy and not debug_oracle_object
                    else drawer_open if targets.is_drawer_transfer() else None
                ),
                fixture_activated=(
                    None if nesy and not debug_oracle_object
                    else fixture_activated if nesy else None
                ),
                gripper_qpos=gripper_qpos,
                phase_targets=(
                    None if nesy and not debug_oracle_object
                    else phase_targets if nesy else None
                ),
                focus_plan_id=active_plan_id if nesy else None,
                contact_truth=None if nesy and not debug_oracle_object else contact_truth,
                geometry_consistent=(
                    None if nesy and not debug_oracle_object
                    else geometry_consistent
                ),
                target_visible=None if nesy and not debug_oracle_object else target_visible,
                dest_visible=None if nesy and not debug_oracle_object else dest_visible,
                mechanism_position=(
                    None if nesy and not debug_oracle_object
                    else mechanism_position
                ),
                state_progressed=(
                    None if nesy and not debug_oracle_object
                    else state_progressed
                ),
                desired_state_observed=(
                    None if nesy and not debug_oracle_object
                    else desired_state_observed
                ),
                control_dt=0.05 if nesy else None,
                oracle_object_prior_xy=oracle_object_prior_xy,
                strict_rgb=bool(nesy and not debug_oracle_object),
            )
            if on_policy_action is not None:
                response = client.last_response
                skill = response.get("skill")
                skill = skill if isinstance(skill, Mapping) else {}
                on_policy_action(
                    suite_name=suite_name,
                    task_id=int(task_id),
                    trial_id=int(trial),
                    step=int(steps),
                    phase_idx=int(response.get("phase_idx", phase_idx)),
                    phase_name=str(response.get("phase_name", "")),
                    skill_state=str(
                        response.get("skill_state")
                        or skill.get("state", "")
                    ),
                    focus_selection=str(
                        response.get("focus_selection", "")
                    ),
                    object_missing=bool(response.get("object_missing", True)),
                )
            if nesy:
                response_plan_id = str(client.last_response.get("focus_plan_id", ""))
                if response_plan_id != active_plan_id:
                    raise RuntimeError(
                        "NeSy policy changed focus_plan_id during an episode; "
                        "the phase target contract is no longer valid"
                    )
                phase_idx = int(client.last_response.get("phase_idx", phase_idx))
            response = client.last_response
            policy_terminal_active, policy_terminal_reason = _policy_terminal(
                response
            )
            event_phase = int(response.get("phase_idx", phase_idx))
            trace_target_pos = target_pos
            trace_dest_pos = dest_pos
            trace_phase_target = None
            trace_affordance_pos = None
            if phase_targets and 0 <= event_phase < len(phase_targets):
                # The server may advance phase before producing this action.
                # Record the geometry actually used for that action, not the
                # request's previous-phase scalar compatibility fields.
                trace_target_pos = phase_targets[event_phase]["target_pos"]
                trace_dest_pos = phase_targets[event_phase]["dest_pos"]
                trace_phase_target = phase_targets[event_phase]
                trace_affordance_pos = trace_phase_target.get(
                    "interaction_pos"
                )
            if not phase_events or event_phase != phase_events[-1]["phase_idx"] \
                    or bool(response.get("phase_changed", False)):
                phase_events.append({
                    "step": steps,
                    "phase_idx": event_phase,
                    "phase_changed": bool(response.get("phase_changed", False)),
                    "transition_event": response.get("transition_event"),
                    "focus_prompt": response.get("focus_prompt") or prompt,
                    "sub_instruction": response.get("sub_instruction"),
                })
            action = np.asarray(action, dtype=np.float32).reshape(-1)
            if action.size < 7:
                action = np.pad(action, (0, 7 - action.size))
            action = action[:7]
            feedback = response.get("place_contact_feedback")
            if (
                stop_after_calibration_probe
                and isinstance(feedback, Mapping)
            ):
                if is_isolated_calibration_probe_action(response, action):
                    completed_calibration_probe_steps += 1
                    calibration_probe_last_action_step = steps
                    completed_calibration_probe_observation_steps = 0
                elif (
                    completed_calibration_probe_steps >= calibration_probe_steps
                    and is_isolated_calibration_probe_observation_action(
                        response, action
                    )
                ):
                    completed_calibration_probe_observation_steps += 1
                elif (
                    completed_calibration_probe_steps
                    and (
                        completed_calibration_probe_steps < calibration_probe_steps
                        or completed_calibration_probe_observation_steps
                        < calibration_probe_observation_steps
                    )
                ):
                    # Any unrecognized frame interrupts the calibration receipt.
                    completed_calibration_probe_steps = 0
                    completed_calibration_probe_observation_steps = 0
                    calibration_probe_last_action_step = None
            opening = (
                abs(float(gripper_qpos[0] - gripper_qpos[1]))
                if gripper_qpos.size >= 2
                else 0.08
            )
            opening_velocity = (
                0.0
                if dagger_previous_opening is None
                else (opening - dagger_previous_opening) / 0.05
            )
            dagger_previous_opening = opening
            if dagger_output is not None and trace_phase_target is not None:
                from collect_recovery_rollouts import _body_mask

                teacher_action, teacher = _dagger_oracle_action(
                    env,
                    focus_phases[event_phase],
                    trace_phase_target,
                    ee_pose,
                    gripper_qpos,
                    dagger_controllers,
                )
                target_error = teacher.get("target_error_m")
                teacher_phase = str(teacher.get("controller_phase", ""))
                contact_band_sample = bool(
                    (
                        isinstance(target_error, (int, float))
                        and float(dagger_contact_min)
                        <= float(target_error)
                        <= float(dagger_contact_max)
                    )
                    or "actuate" in teacher_phase
                    or "contact" in teacher_phase
                )
                mask_body = str(
                    trace_phase_target.get("interaction_body")
                    or trace_phase_target.get("target_body")
                    or ""
                )
                identity_sample_allowed = (
                    _dagger_identity_sample_allowed(response)
                    if nesy
                    else bool(mask_body)
                )
                if identity_sample_allowed:
                    focus_selection = str(
                        response.get("focus_selection", "")
                    )
                    dagger_samples.append(
                        {
                            "teacher_action": teacher_action,
                            "policy_action": action.copy(),
                            "qpos": np.concatenate(
                                [
                                    joint[:7],
                                    np.asarray(
                                        [opening, opening_velocity],
                                        dtype=np.float32,
                                    ),
                                ]
                            ),
                            "ee_pose": ee_pose.copy(),
                            "head_image": focus.copy(),
                            "wrist_image": (
                                wrist.copy()
                                if wrist is not None
                                else np.zeros_like(focus)
                            ),
                            "target_mask": _body_mask(
                                env,
                                mask_body,
                                camera_name="agentview",
                                image_size=img_size,
                            ),
                            "teacher": teacher,
                            "contact_band": contact_band_sample,
                            "phase_name": focus_phases[event_phase].name,
                            "identity": {
                                "focus_selection": (
                                    focus_selection
                                    if nesy
                                    else "local_sim_truth_body_resolution"
                                ),
                                "candidate_verifier": response.get(
                                    "candidate_verifier"
                                ),
                                "visibility_state": response.get(
                                    "visibility_state"
                                ),
                                "body": mask_body,
                                "source": (
                                    "nesy_verified"
                                    if nesy
                                    else "local_task_decomposition"
                                ),
                            },
                        }
                    )
            approach_direction = _known_affordance_direction(
                trace_phase_target, "approach_direction"
            )
            mechanism_axis = _known_affordance_direction(
                trace_phase_target, "mechanism_axis"
            )
            action_projection_approach = (
                float(np.dot(action[:3], approach_direction))
                if approach_direction is not None
                else float("nan")
            )
            action_projection_mechanism = (
                float(np.dot(action[:3], mechanism_axis))
                if mechanism_axis is not None
                else float("nan")
            )
            if gripper_close_command_step < 0 and float(action[6]) >= 0.35:
                gripper_close_command_step = steps

            obs, reward, done, info = env.step(action.tolist())
            steps += 1
            ee_pos_after = np.asarray(
                obs.get("robot0_eef_pos", ee_pos), dtype=np.float32
            ).reshape(-1)
            if ee_pos_after.size >= 3 and np.isfinite(ee_pos_after[:3]).all():
                cumulative_ee_displacement += float(
                    np.linalg.norm(ee_pos_after[:3] - ee_pos)
                )
            trace_contact = False
            if isinstance(trace_phase_target, dict):
                trace_contact = _body_contact_truth(
                    env, str(trace_phase_target.get("target_body") or "")
                )
            contact_hold_steps = (
                contact_hold_steps + 1 if trace_contact else 0
            )
            # Keep the legacy local phase heuristic only for the base policy.
            # NeSy phase state comes exclusively from the server response.
            if not nesy:
                # A close command precedes physical contact by several control
                # steps, so use observed finger separation and proximity.
                actual_gripper = np.asarray(
                    obs.get("robot0_gripper_qpos", [0.04, -0.04]), dtype=np.float32
                ).reshape(-1)
                source_pos_after = _body_position(env, source_body)
                ee_pos_after = np.asarray(
                    obs.get("robot0_eef_pos", np.zeros(3)), dtype=np.float32
                )
                near_source = source_pos_after is not None and float(
                    np.linalg.norm(ee_pos_after - source_pos_after)
                ) < 0.06
                if actual_gripper.size >= 2 \
                        and abs(float(actual_gripper[0] - actual_gripper[1])) < 0.04 \
                        and (near_source or not source_body):
                    grasped = True
            if targets.is_drawer_transfer() and not drawer_open:
                drawer_open = _drawer_opened(env, drawer_joint, drawer_initial_qpos)
            try:
                libero_success = bool(env.check_success())
            except Exception:
                libero_success = bool(done)
            external_bddl_success = bool(external_bddl_success or libero_success)
            if strict_completion is not None:
                strict_completion.observe(
                    response,
                    libero_success=libero_success,
                    step=steps,
                )
            if trace_writer is not None:
                trace_phase = (
                    focus_phases[event_phase]
                    if 0 <= event_phase < len(focus_phases)
                    else None
                )
                trace_writer.append(
                    action=action,
                    joint=joint,
                    ee_pos=ee_pos,
                    ee_quat=ee_quat,
                    gripper_qpos=gripper_qpos,
                    target_pos=trace_target_pos,
                    dest_pos=trace_dest_pos,
                    source_pos=source_pos,
                    affordance_pos=trace_affordance_pos,
                    approach_direction=approach_direction,
                    mechanism_axis=mechanism_axis,
                    action_projection_approach=action_projection_approach,
                    action_projection_mechanism=action_projection_mechanism,
                    cumulative_ee_displacement=cumulative_ee_displacement,
                    contact_hold_steps=contact_hold_steps,
                    gripper_close_command_step=gripper_close_command_step,
                    reward=reward,
                    done=done,
                    libero_success=libero_success,
                    phase_idx=event_phase,
                    phase_name=trace_phase.name if trace_phase is not None else None,
                    phase_role=trace_phase.role if trace_phase is not None else None,
                    phase_prompt=(
                        response.get("focus_prompt")
                        or (trace_phase.prompt if trace_phase is not None else prompt)
                    ),
                    phase_changed=bool(response.get("phase_changed", False)),
                    policy_response=response,
                    skill=response.get("skill", response.get("skill_name")),
                    recovery=response.get(
                        "recovery_status",
                        response.get("recovery", response.get("recovery_state")),
                    ),
                    info=info if isinstance(info, dict) else {"raw": info},
                )
                # Publish an auditable checkpoint during long RGB rollouts.
                # This is diagnostics-only and never feeds data back to policy.
                if (steps + 1) % 25 == 0:
                    trace_writer.snapshot()
            # Video allocations are per evaluation invocation, not global trial IDs.
            # A non-zero trial offset selects a reproducible initial state and
            # must not silently disable capture for that rollout.
            if video_dir is not None and should_capture_video(
                local_trial=local_trial,
                video_limit=video_limit,
            ):
                frames.append(video_frame if video_frame is not None else focus)
            if _calibration_probe_observed(
                current_step=steps,
                completed_probe_steps=completed_calibration_probe_steps,
                required_probe_steps=calibration_probe_steps,
                completed_observation_steps=(
                    completed_calibration_probe_observation_steps
                ),
                required_observation_steps=calibration_probe_observation_steps,
                last_probe_action_step=calibration_probe_last_action_step,
            ):
                # Preserve the bounded probe plus every explicit closed-gripper
                # observation before generic retry recovery dominates the trace.
                terminal_reason = "calibration_probe_observed"
                break
            if strict_completion is not None:
                if strict_completion.complete:
                    terminal_reason = "strict_g8_completion"
                    break
                if done or policy_terminal_active:
                    if strict_completion.defer_early_termination(
                        current_step=steps,
                        max_extra_steps=g8_post_success_observation_steps,
                    ):
                        # Keep the frozen policy running after LIBERO's early
                        # On predicate so its bounded release transaction can
                        # complete and be observed in a later RGB frame.
                        strict_termination_deferred_steps += 1
                        continue
                    terminal_reason = (
                        "strict_g8_completion_timeout"
                        if external_bddl_success
                        else policy_terminal_reason
                        if policy_terminal_active
                        else "environment_done_without_bddl_success"
                    )
                    break
            elif done or policy_terminal_active:
                terminal_reason = (
                    "libero_success"
                    if libero_success
                    else policy_terminal_reason
                    if policy_terminal_active
                    else "environment_done_without_bddl_success"
                )
                break

        strict_success = bool(
            strict_completion.complete if strict_completion is not None else False
        )
        success = strict_success if strict_completion is not None else external_bddl_success
        if strict_completion is not None and not strict_success:
            terminal_reason = (
                terminal_reason
                if terminal_reason != "max_steps"
                else "strict_g8_completion_timeout"
                if external_bddl_success
                else "max_steps"
            )
        successes += int(success)
        trace_artifact = None
        if trace_writer is not None:
            completed_trace = trace_writer.finish()
            trace_artifact = {
                "schema_version": TRACE_SCHEMA_VERSION,
                "num_steps": int(completed_trace["num_steps"]),
                "npz_path": _relative_artifact_path(
                    Path(completed_trace["npz_path"]), artifact_base
                ),
                "jsonl_path": _relative_artifact_path(
                    Path(completed_trace["jsonl_path"]), artifact_base
                ),
            }
        video_path = None
        if video_dir is not None and frames:
            video_dir.mkdir(parents=True, exist_ok=True)
            tag = "success" if success else "fail"
            video_file = video_dir / f"{suite_name}_task{task_id}_trial{trial}_{tag}.mp4"
            imageio.mimsave(str(video_file), frames, fps=20)
            video_path = _relative_artifact_path(video_file, artifact_base)

        dagger_episode = (
            _write_dagger_episode(
                dagger_output,
                suite_name=suite_name,
                task_id=task_id,
                task_name=str(task.name),
                language=str(language),
                trial_id=trial,
                initial_state_index=initial_state_index,
                samples=dagger_samples,
            )
            if dagger_output is not None
            else None
        )
        diagnostics = {}
        for key in ("phase_idx", "phase_changed", "transition_event",
                    "focus_prompt", "focus_plan_id", "focus_selection", "object_missing"):
            value = client.last_response.get(key)
            if value is None or isinstance(value, (str, int, float, bool)):
                if key in client.last_response:
                    diagnostics[key] = value
        trial_finished_at = datetime.now(timezone.utc)
        phase_plan = [
            {
                "index": index,
                "name": phase.name,
                "prompt": phase.prompt,
                "role": phase.role,
                "transition_event": phase.transition_event,
                "body": phase_bodies[index] or None,
            }
            for index, phase in enumerate(focus_phases)
        ]
        trial_records.append({
            "schema_version": "libero-eval-trial-v2",
            "record_id": f"{suite_name}:task{task_id}:trial{trial}",
            "suite": suite_name,
            "task_id": task_id,
            "task_name": task.name,
            "language": language,
            "trial_id": trial,
            "initial_state_index": initial_state_index,
            "policy_seed": trial_policy_seed if nesy else None,
            "rng_contract": rng_contract,
            "policy_rng_contract": reset_reply.get("rng_contract")
            if nesy else None,
            "success": success,
            "bddl_success": external_bddl_success,
            "strict_success": strict_success if strict_completion is not None else None,
            "strict_completion": (
                {
                    **strict_completion.to_payload(),
                    "post_success_observation_budget": int(
                        g8_post_success_observation_steps
                    ),
                    "deferred_termination_steps": strict_termination_deferred_steps,
                }
                if strict_completion is not None
                else None
            ),
            "status": "success" if success else "fail",
            "termination": (
                "strict_success"
                if strict_success
                else "success"
                if success
                else "policy_terminal"
                if policy_terminal_active
                else "max_steps"
            ),
            "termination_reason": terminal_reason,
            "steps": steps,
            "max_steps": max_steps,
            "elapsed_seconds": round(time.perf_counter() - trial_started, 3),
            "started_at": trial_started_at.isoformat(),
            "finished_at": trial_finished_at.isoformat(),
            "video_path": video_path,
            "video_saved": video_path is not None,
            "video_frames": len(frames),
            "trace": trace_artifact,
            "dagger_episode": dagger_episode,
            "final_phase_index": int(phase_idx),
            "final_prompt": str(prompt),
            "focus_plan_id": active_plan_id,
            "phase_plan": phase_plan,
            "phase_events": phase_events,
            "policy": {"nesy": bool(nesy), "use_wrist": bool(use_wrist)},
            "diagnostics": diagnostics,
        })
        if on_trial_complete is not None:
            on_trial_complete(trial_records[-1])
        print(f"    [{suite_name} task{task_id}] trial {local_trial + 1}/{num_trials} "
              f"-> {'SUCCESS' if success else 'fail'} ({successes}/{trial + 1})",
              flush=True)

    env.close()
    rate = successes / max(num_trials, 1)
    return {
        "task_id": task_id,
        "task_name": task.name,
        "language": language,
        "source_prompt": source_prompt,
        "destination_prompt": targets.destination,
        "phase_aware": targets.is_pick_and_place(),
        "successes": successes,
        "trials": num_trials,
        "success_rate": rate,
        "num_initial_states": int(n_init),
        "initial_state_indices": [
            int(record["initial_state_index"]) for record in trial_records
        ],
        "video_limit": int(video_limit),
        "video_image_size": int(video_img_size) if int(video_img_size) > 0 else int(img_size),
        "rollouts": trial_records,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LIBERO eval for ControlVLA policy.")
    p.add_argument("--suites", nargs="+",
                   default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--num-trials", type=int, default=50,
                   help="Rollouts per task (LIBERO standard = 50).")
    p.add_argument(
        "--trial-offset",
        type=int,
        default=0,
        help="Start from this fixed LIBERO initial-state index.",
    )
    p.add_argument(
        "--initial-state-indices",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Explicit, unique LIBERO initial-state indices. When supplied, "
            "their order defines trial order and must match --num-trials."
        ),
    )
    p.add_argument("--task-ids", type=int, nargs="*", default=None,
                   help="Subset of task ids (default: all 10 in the suite).")
    p.add_argument("--max-steps", type=int, default=None,
                   help="Override per-suite max rollout length.")
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--use-wrist", action="store_true", default=True)
    p.add_argument("--no-wrist", dest="use_wrist", action="store_false")
    p.add_argument("--nesy", action="store_true",
                   help="Target the NeSy policy server: send the full instruction "
                        "on reset so the server manages phase/sub-instruction itself.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=12700)
    p.add_argument(
        "--policy-request-timeout",
        type=float,
        default=180.0,
        help=(
            "Maximum seconds for one policy RPC before recording a bounded "
            "infrastructure failure."
        ),
    )
    p.add_argument("--video-dir", default=None)
    p.add_argument(
        "--video-img-size",
        type=int,
        default=0,
        help=(
            "Display-only agent-view render resolution. The policy still receives "
            "--img-size observations; 0 records those observations unchanged."
        ),
    )
    p.add_argument(
        "--observation-snapshot-dir",
        default=None,
        help=(
            "Diagnostics-only directory for selected raw head/wrist policy "
            "observations; does not affect policy inputs or control."
        ),
    )
    p.add_argument(
        "--observation-snapshot-steps",
        type=int,
        nargs="*",
        default=[],
        help=(
            "Policy-observation step indices to save under "
            "--observation-snapshot-dir."
        ),
    )
    p.add_argument("--results-json", default=None)
    p.add_argument("--trace-dir", default=None,
                   help="Per-step trace directory. By default traces are stored "
                        "under a sibling traces/<run> directory.")
    p.add_argument(
        "--dagger-output",
        default=None,
        help=(
            "Optional raw policy-in-loop DAgger dataset root. Simulator "
            "truth labels are recorded but never sent to the policy."
        ),
    )
    p.add_argument(
        "--dagger-contact-min",
        type=float,
        default=0.025,
        help="Minimum teacher target error retained for contact-band DAgger.",
    )
    p.add_argument(
        "--dagger-contact-max",
        type=float,
        default=0.08,
        help="Maximum teacher target error retained for contact-band DAgger.",
    )
    p.add_argument("--trace", dest="trace", action="store_true",
                   help="Enable per-trial NPZ+JSONL traces (default).")
    p.add_argument("--no-trace", dest="trace", action="store_false",
                   help="Disable per-trial traces.")
    p.set_defaults(trace=True)
    p.add_argument("--decomposition", default=str(DEFAULT_DECOMPOSITION))
    p.add_argument("--video-limit", type=int, default=3,
                   help="Save videos for this many trials per task (default: 3; "
                        "-1 saves every trial; 0 disables videos).")
    p.add_argument("--run-name", default=None,
                   help="Optional human-readable label stored in the result JSON.")
    p.add_argument("--model-label", default=None,
                   help="Optional model/checkpoint label stored in the result JSON.")
    p.add_argument(
        "--debug-oracle-object",
        action="store_true",
        help="Privileged diagnostic: send simulator target pixels for candidate selection.",
    )
    p.add_argument(
        "--policy-seed",
        type=int,
        default=0,
        help="Base diffusion seed; task/state offsets are deterministic.",
    )
    p.add_argument(
        "--require-g8-strict-completion",
        action="store_true",
        help=(
            "For LIBERO Goal task 8 only, continue briefly after an early "
            "On predicate and require committed release, physical opening, "
            "and a later post-release relation confirmation."
        ),
    )
    p.add_argument(
        "--g8-post-success-observation-steps",
        type=int,
        default=48,
        help="Maximum extra G8 control frames after an early On predicate.",
    )
    p.add_argument(
        "--allow-truncated-nesy-contract",
        action="store_true",
        help=(
            "Calibration-only escape hatch for a bounded G8 probe trace. "
            "It marks the output non-comparable and is rejected for DAgger, "
            "strict completion, or any task other than LIBERO Goal task 8."
        ),
    )
    p.add_argument(
        "--stop-after-calibration-probe",
        action="store_true",
        help=(
            "Calibration-only: finish after one closed-gripper probe and its "
            "following RGB observation. Requires --allow-truncated-nesy-contract."
        ),
    )
    p.add_argument(
        "--calibration-probe-steps",
        type=int,
        default=1,
        help=(
            "Calibration-only: consecutive closed-gripper probe actions to "
            "retain before the following RGB observation."
        ),
    )
    p.add_argument(
        "--calibration-probe-observation-steps",
        type=int,
        default=1,
        help=(
            "Calibration-only: exact isolated zero-motion observations to "
            "retain after the closed-gripper probe."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if (
        args.dagger_contact_min < 0.0
        or args.dagger_contact_max <= args.dagger_contact_min
    ):
        raise ValueError(
            "DAgger contact band requires 0 <= min < max"
        )
    if args.require_g8_strict_completion and not args.nesy:
        raise ValueError("strict G8 completion requires --nesy")
    if args.allow_truncated_nesy_contract:
        if not args.nesy:
            raise ValueError("truncated NeSy calibration requires --nesy")
        if args.dagger_output:
            raise ValueError("truncated NeSy calibration forbids DAgger output")
        if args.require_g8_strict_completion:
            raise ValueError("truncated NeSy calibration forbids strict completion")
        if args.suites != ["libero_goal"] or args.task_ids != [8]:
            raise ValueError(
                "truncated NeSy calibration is limited to LIBERO Goal task 8"
            )
        if args.max_steps is None or args.max_steps < 1:
            raise ValueError("truncated NeSy calibration requires --max-steps")
    if args.stop_after_calibration_probe and not args.allow_truncated_nesy_contract:
        raise ValueError(
            "stop-after-calibration-probe requires truncated NeSy calibration"
        )
    if args.calibration_probe_steps < 1:
        raise ValueError("calibration probe steps must be positive")
    if args.calibration_probe_observation_steps < 1:
        raise ValueError("calibration probe observation steps must be positive")
    if (
        args.calibration_probe_steps != 1
        and not args.allow_truncated_nesy_contract
    ):
        raise ValueError(
            "custom calibration probe steps require truncated NeSy calibration"
        )
    if (
        args.calibration_probe_observation_steps != 1
        and not args.allow_truncated_nesy_contract
    ):
        raise ValueError(
            "custom calibration probe observation steps require truncated "
            "NeSy calibration"
        )
    if args.g8_post_success_observation_steps < 1:
        raise ValueError("G8 post-success observation steps must be positive")
    if args.policy_request_timeout <= 0.0:
        raise ValueError("policy request timeout must be positive")
    if args.initial_state_indices is not None:
        validate_initial_state_indices(
            args.initial_state_indices,
            num_trials=args.num_trials,
        )
    _load_runtime_dependencies()
    client = PolicyClient(
        host=args.host,
        port=args.port,
        request_timeout=float(args.policy_request_timeout),
    )
    client.connect()
    started_at = datetime.now(timezone.utc)
    ping = client.ping()
    print(f"[eval] policy server ready: {ping}", flush=True)

    benchmark_dict = benchmark.get_benchmark_dict()
    video_dir = Path(args.video_dir) if args.video_dir else None
    observation_snapshot_dir = (
        Path(args.observation_snapshot_dir)
        if args.observation_snapshot_dir
        else None
    )
    observation_snapshot_steps = {
        int(step) for step in args.observation_snapshot_steps
    }
    artifact_base = Path(args.results_json).parent if args.results_json else None
    decomposition_path = Path(args.decomposition).expanduser()
    decomposition = json.loads(decomposition_path.read_text()) \
        if decomposition_path.exists() else {}
    results_path = Path(args.results_json) if args.results_json else None
    run_name = args.run_name or started_at.strftime("libero-%Y%m%dT%H%M%SZ")
    trace_dir = None
    if args.trace:
        if args.trace_dir:
            trace_dir = Path(args.trace_dir).expanduser()
        elif results_path is not None:
            trace_dir = results_path.parent / "traces" / run_name
        else:
            trace_dir = HERE / "results" / "traces" / run_name

    all_results = {
        "schema_version": "libero-eval-v1",
        "run": {
            "name": run_name,
            "started_at": started_at.isoformat(),
            "suites_requested": list(args.suites),
            "num_trials_requested": int(args.num_trials),
            "trial_offset": int(args.trial_offset),
            "initial_state_indices": (
                [int(value) for value in args.initial_state_indices]
                if args.initial_state_indices is not None
                else None
            ),
            "video_limit": int(args.video_limit),
            "model_label": args.model_label,
            "policy_server": ping,
            "policy_request_timeout_seconds": float(
                args.policy_request_timeout
            ),
            "nesy": bool(args.nesy),
            "use_wrist": bool(args.use_wrist),
            "debug_oracle_object": bool(args.debug_oracle_object),
            "policy_seed": int(args.policy_seed),
            "require_g8_strict_completion": bool(
                args.require_g8_strict_completion
            ),
            "g8_post_success_observation_steps": int(
                args.g8_post_success_observation_steps
            ),
            "calibration_only": bool(args.allow_truncated_nesy_contract),
            "success_rates_comparable": not bool(
                args.allow_truncated_nesy_contract
            ),
            "calibration_stop_after_probe": bool(
                args.stop_after_calibration_probe
            ),
            "calibration_probe_steps": int(args.calibration_probe_steps),
            "calibration_probe_observation_steps": int(
                args.calibration_probe_observation_steps
            ),
            "rng_contract_schema_version": RNG_CONTRACT_SCHEMA_VERSION,
            "rgb_policy_contract_version": (
                RGB_POLICY_CONTRACT_VERSION
                if args.nesy and not args.debug_oracle_object
                else None
            ),
            "trace": {
                "enabled": trace_dir is not None,
                "schema_version": TRACE_SCHEMA_VERSION if trace_dir is not None else None,
                "directory": (
                    _relative_artifact_path(trace_dir, artifact_base)
                    if trace_dir is not None else None
                ),
            },
            "progress": {
                "status": "running",
                "completed_rollouts": 0,
                "updated_at": started_at.isoformat(),
            },
        },
    }
    if results_path is not None:
        _write_json_atomic(results_path, all_results)
    for suite_name in args.suites:
        bench_key = SUITE_TO_BENCHMARK.get(suite_name, suite_name)
        task_suite = benchmark_dict[bench_key]()
        n_tasks = task_suite.n_tasks
        task_ids = args.task_ids if args.task_ids is not None else list(range(n_tasks))
        max_steps = evaluation_max_steps(
            suite_name,
            nesy=bool(args.nesy),
            requested_max_steps=args.max_steps,
        )
        print(f"\n[eval] suite={suite_name} tasks={task_ids} "
              f"trials={args.num_trials} max_steps={max_steps}", flush=True)

        suite_payload = {"mean_success_rate": 0.0, "tasks": []}
        all_results[suite_name] = suite_payload
        suite_results = suite_payload["tasks"]
        for task_id in task_ids:
            task_progress = {"completed": 0}

            def save_progress(trial_record, *, current_task_id=task_id):
                if results_path is None:
                    return
                trial_record["run_name"] = all_results["run"]["name"]
                trial_record["model_label"] = all_results["run"]["model_label"]
                trial_path = (
                    results_path.parent / "trials" / suite_name /
                    f"task_{current_task_id:02d}" /
                    f"trial_{int(trial_record['trial_id']):04d}.json"
                )
                trial_record["artifact_path"] = _relative_artifact_path(
                    trial_path, results_path.parent
                )
                _write_json_atomic(trial_path, trial_record)
                task_progress["completed"] += 1
                progress = all_results["run"].setdefault("progress", {})
                progress.update({
                    "status": "running",
                    "suite": suite_name,
                    "task_id": current_task_id,
                    "trial_id": trial_record["trial_id"],
                    "latest_trial_artifact": trial_record["artifact_path"],
                    "completed_rollouts": int(progress.get("completed_rollouts", 0)) + 1,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                })
                _write_json_atomic(results_path, all_results)

            def save_policy_heartbeat(
                *,
                suite_name: str,
                task_id: int,
                trial_id: int,
                step: int,
                phase_idx: int,
                phase_name: str,
                skill_state: str,
                focus_selection: str,
                object_missing: bool,
            ) -> None:
                if results_path is None:
                    return
                progress = all_results["run"].setdefault("progress", {})
                progress.update({
                    "status": "running",
                    "suite": suite_name,
                    "task_id": int(task_id),
                    "trial_id": int(trial_id),
                    "last_policy_action_step": int(step),
                    "phase_idx": int(phase_idx),
                    "phase_name": str(phase_name),
                    "skill_state": str(skill_state),
                    "focus_selection": str(focus_selection),
                    "object_missing": bool(object_missing),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                })
                _write_json_atomic(results_path, all_results)

            try:
                res = run_task(
                    client, task_suite, suite_name, task_id,
                    num_trials=args.num_trials, max_steps=max_steps,
                    img_size=args.img_size,
                    video_dir=video_dir,
                    observation_snapshot_dir=observation_snapshot_dir,
                    observation_snapshot_steps=observation_snapshot_steps,
                    use_wrist=args.use_wrist,
                    nesy=args.nesy,
                    decomposition=decomposition,
                    artifact_base=artifact_base,
                    trace_dir=trace_dir,
                    video_limit=args.video_limit,
                    video_img_size=args.video_img_size,
                    debug_oracle_object=args.debug_oracle_object,
                    policy_seed=args.policy_seed,
                    trial_offset=args.trial_offset,
                    initial_state_indices=args.initial_state_indices,
                    dagger_output=(
                        Path(args.dagger_output).expanduser()
                        if args.dagger_output
                        else None
                    ),
                    dagger_contact_min=float(args.dagger_contact_min),
                    dagger_contact_max=float(args.dagger_contact_max),
                    require_g8_strict_completion=bool(
                        args.require_g8_strict_completion
                    ),
                    g8_post_success_observation_steps=int(
                        args.g8_post_success_observation_steps
                    ),
                    allow_truncated_nesy_contract=bool(
                        args.allow_truncated_nesy_contract
                    ),
                    stop_after_calibration_probe=bool(
                        args.stop_after_calibration_probe
                    ),
                    calibration_probe_steps=int(args.calibration_probe_steps),
                    calibration_probe_observation_steps=int(
                        args.calibration_probe_observation_steps
                    ),
                    on_trial_complete=save_progress,
                    on_policy_action=save_policy_heartbeat,
                )
            except BaseException as exc:
                if results_path is not None:
                    failed_at = datetime.now(timezone.utc)
                    task_meta = task_suite.get_task(task_id)
                    error_record = {
                        "schema_version": "libero-eval-trial-v2",
                        "record_id": (
                            f"{suite_name}:task{task_id}:"
                            f"trial{task_progress['completed']}"
                        ),
                        "suite": suite_name,
                        "task_id": task_id,
                        "task_name": task_meta.name,
                        "language": task_meta.language,
                        "trial_id": task_progress["completed"],
                        "initial_state_index": None,
                        "success": False,
                        "status": "error",
                        "termination": (
                            "policy_timeout"
                            if isinstance(exc, PolicyRequestTimeout)
                            else "error"
                        ),
                        "termination_reason": (
                            "policy_request_timeout"
                            if isinstance(exc, PolicyRequestTimeout)
                            else None
                        ),
                        "steps": None,
                        "max_steps": max_steps,
                        "elapsed_seconds": None,
                        "started_at": None,
                        "finished_at": failed_at.isoformat(),
                        "video_path": None,
                        "video_saved": False,
                        "video_frames": 0,
                        "trace": None,
                        "final_phase_index": None,
                        "final_prompt": None,
                        "focus_plan_id": None,
                        "phase_plan": [],
                        "phase_events": [],
                        "policy": {"nesy": bool(args.nesy), "use_wrist": bool(args.use_wrist)},
                        "diagnostics": (
                            {
                                "policy_request_timeout_seconds": float(
                                    args.policy_request_timeout
                                )
                            }
                            if isinstance(exc, PolicyRequestTimeout)
                            else {}
                        ),
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                    }
                    try:
                        save_progress(error_record)
                    except Exception as artifact_exc:
                        all_results["run"]["progress"]["artifact_error"] = (
                            f"{type(artifact_exc).__name__}: {artifact_exc}"
                        )
                    all_results["run"]["progress"].update({
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                        "updated_at": failed_at.isoformat(),
                    })
                    all_results["run"]["finished_at"] = failed_at.isoformat()
                    _write_json_atomic(results_path, all_results)
                client.close()
                raise
            suite_results.append(res)
            suite_payload["mean_success_rate"] = float(np.mean(
                [result["success_rate"] for result in suite_results]
            ))
            if results_path is not None:
                _write_json_atomic(results_path, all_results)
            print(f"  [{suite_name}] task {task_id} success_rate="
                  f"{res['success_rate']:.3f}", flush=True)

        mean_rate = suite_payload["mean_success_rate"] if suite_results else 0.0
        print(f"[eval] === {suite_name} mean success rate: {mean_rate:.3f} ===",
              flush=True)

    suite_means = [
        all_results[suite_name]["mean_success_rate"] for suite_name in args.suites
    ]
    overall = float(np.mean(suite_means)) if suite_means else 0.0
    all_results["overall_mean_success_rate"] = overall
    finished_at = datetime.now(timezone.utc)
    all_results["run"]["finished_at"] = finished_at.isoformat()
    all_results["run"]["elapsed_seconds"] = round(
        (finished_at - started_at).total_seconds(), 3
    )
    all_results["run"]["progress"].update({
        "status": "completed",
        "updated_at": finished_at.isoformat(),
    })
    print(f"\n[eval] OVERALL mean success rate across suites: {overall:.3f}",
          flush=True)

    if args.results_json:
        out = Path(args.results_json)
        taxonomy_path = out.parent / "failure_taxonomy.json"
        taxonomy = build_failure_taxonomy(
            all_results,
            artifact_base=out.parent,
        )
        _write_json_atomic(taxonomy_path, taxonomy)
        all_results["run"]["failure_taxonomy"] = {
            "schema_version": taxonomy["schema_version"],
            "path": _relative_artifact_path(taxonomy_path, out.parent),
            "category_counts": taxonomy["category_counts"],
        }
        _write_json_atomic(out, all_results)
        print(f"[eval] results saved to {out}", flush=True)

    client.close()


if __name__ == "__main__":
    main()

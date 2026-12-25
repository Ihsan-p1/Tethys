"""Discrete action space mapped onto upstream GameScaling ViZDoom ActionChunks."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _resolve_upstream_vizdoom_root() -> Path:
    env_root = os.environ.get("GAMESCALING_ROOT")
    base = Path(env_root) if env_root else Path(__file__).resolve().parent.parent.parent / "upstream"
    return base / "evaluation" / "bench_eval" / "vizdoom"


UPSTREAM_VIZDOOM_ROOT = _resolve_upstream_vizdoom_root()


def _ensure_upstream_path() -> None:
    root_str = str(_resolve_upstream_vizdoom_root())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


@dataclass(frozen=True)
class DiscreteAction:
    """One discrete RL action expressed in upstream 200 ms chunk coordinates."""

    name: str
    mouse: tuple[float, float, float]
    keys: tuple[str, ...]


# 9 discrete actions spanning rotation, firing, movement, and strafing.
# Mouse X is per-mille of screen width over 200 ms (X>0 right, X<0 left).
DISCRETE_ACTIONS: tuple[DiscreteAction, ...] = (
    DiscreteAction("noop", (0.0, 0.0, 0.0), ()),
    DiscreteAction("turn_left", (-160.0, 0.0, 0.0), ()),
    DiscreteAction("turn_right", (160.0, 0.0, 0.0), ()),
    DiscreteAction("fire", (0.0, 0.0, 0.0), ("LB",)),
    DiscreteAction("turn_left_fire", (-120.0, 0.0, 0.0), ("LB",)),
    DiscreteAction("turn_right_fire", (120.0, 0.0, 0.0), ("LB",)),
    DiscreteAction("move_forward", (0.0, 0.0, 0.0), ("W",)),
    DiscreteAction("strafe_left_fire", (0.0, 0.0, 0.0), ("A", "LB")),
    DiscreteAction("strafe_right_fire", (0.0, 0.0, 0.0), ("D", "LB")),
)


def action_to_chunk(action_idx: int) -> Any:
    """Convert a discrete action index into an upstream ViZDoom ActionChunk."""
    if not isinstance(action_idx, (int,)) or isinstance(action_idx, bool):
        raise ValueError(f"action_idx must be an int, got {type(action_idx).__name__}")
    if action_idx < 0 or action_idx >= len(DISCRETE_ACTIONS):
        raise ValueError(
            f"action_idx out of range: {action_idx} (expected 0..{len(DISCRETE_ACTIONS) - 1})"
        )
    spec = DISCRETE_ACTIONS[action_idx]
    return build_chunk(spec.mouse, spec.keys)


def build_chunk(mouse: tuple[float, float, float], keys: tuple[str, ...]) -> Any:
    """Construct a parsed 6-substep upstream ActionChunk holding `keys` for all 6 tics."""
    _ensure_upstream_path()
    from vizdoom_arena.action import CHUNK_STEPS, ActionChunk  # noqa: PLC0415

    step_keys = list(keys)
    steps = [list(step_keys) for _ in range(CHUNK_STEPS)]
    mx, my, mz = (int(round(v)) for v in mouse)
    groups = " ; ".join(" ".join(g) for g in steps)
    return ActionChunk(
        mouse=(float(mouse[0]), float(mouse[1]), float(mouse[2])),
        steps=steps,
        parsed=True,
        raw_body=f"{mx} {my} {mz} ; {groups}",
    )


def spin_and_fire_action() -> Any:
    """Scripted floor baseline: steady clockwise turn while firing continuously.

    Mirrors the scripted floor benchmark noted in upstream `vizdoom_arena/games.py`.
    """
    return build_chunk((180.0, 0.0, 0.0), ("LB",))

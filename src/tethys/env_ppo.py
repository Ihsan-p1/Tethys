"""ViZDoom PPO environment wrapper sharing exact upstream specs, physics, and seeds."""

from __future__ import annotations

import zlib
from collections import deque
from numbers import Integral
from typing import Any

import numpy as np
from PIL import Image

from .actions import DISCRETE_ACTIONS, _ensure_upstream_path, action_to_chunk

BASE_SEED = 20260831


def episode_seed(game: str, episode_index: int) -> int:
    """Exact upstream deterministic seed schedule (GameScaling commit 4db344a)."""
    return BASE_SEED + zlib.crc32(game.encode("utf-8")) % 1000 + int(episode_index) * 7919


def preprocess_frame(image: Image.Image, size: tuple[int, int] = (84, 84)) -> np.ndarray:
    """Convert an RGB PIL frame into a grayscale uint8 array of shape (H, W)."""
    height, width = size
    gray = image.convert("L").resize((width, height), Image.BILINEAR)
    return np.asarray(gray, dtype=np.uint8)


class FrameStack:
    """Fixed-length temporal stack of preprocessed uint8 frames -> shape (K, H, W)."""

    def __init__(self, num_frames: int = 4, frame_shape: tuple[int, int] = (84, 84)) -> None:
        if num_frames < 1:
            raise ValueError(f"num_frames must be >= 1, got {num_frames}")
        self.num_frames = int(num_frames)
        self.frame_shape = tuple(frame_shape)
        self._buf: deque[np.ndarray] = deque(maxlen=self.num_frames)

    def reset(self, frame: np.ndarray) -> np.ndarray:
        self._validate(frame)
        self._buf.clear()
        for _ in range(self.num_frames):
            self._buf.append(frame.copy())
        return self._stack()

    def append(self, frame: np.ndarray) -> np.ndarray:
        self._validate(frame)
        if not self._buf:
            return self.reset(frame)
        self._buf.append(frame.copy())
        return self._stack()

    def _validate(self, frame: np.ndarray) -> None:
        if frame.shape != self.frame_shape:
            raise ValueError(f"expected frame shape {self.frame_shape}, got {frame.shape}")
        if frame.dtype != np.uint8:
            raise ValueError(f"expected uint8 frame, got {frame.dtype}")

    def _stack(self) -> np.ndarray:
        return np.stack(list(self._buf), axis=0)


class TethysDoomEnv:
    """Single-environment RL wrapper over upstream VizDoomEnv.

    Guarantees identical WADs, `doom_skill=1`, `pdq` 6-tic stepping, score
    definitions, and deterministic episode seeds as `GameScaling` ViZDoom eval.
    """

    def __init__(
        self,
        game: str = "defend_the_center",
        *,
        max_steps: int | None = None,
        frame_size: tuple[int, int] = (84, 84),
        num_frames: int = 4,
        resolution: tuple[int, int] = (640, 480),
        _backend: Any | None = None,
    ) -> None:
        if max_steps is not None and max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.game = str(game)
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        self.num_frames = int(num_frames)
        self.num_actions = len(DISCRETE_ACTIONS)
        self._stack = FrameStack(num_frames=self.num_frames, frame_shape=self.frame_size)
        self._steps = 0
        self._last_seed: int | None = None

        if _backend is not None:
            self._backend = _backend
            self.max_steps = 350 if max_steps is None else int(max_steps)
        else:
            _ensure_upstream_path()
            from vizdoom_arena.env import VizDoomEnv  # noqa: PLC0415
            from vizdoom_arena.games import get_game  # noqa: PLC0415

            spec = get_game(self.game)
            self.max_steps = int(spec.max_steps if max_steps is None else max_steps)
            self._backend = VizDoomEnv(
                spec,
                resolution=resolution,
                render_hud=True,
                render_crosshair=True,
                clock_mode="pdq",
            )

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        self._steps = 0
        self._last_seed = int(seed) if seed is not None else None
        raw_img = self._backend.reset(seed=self._last_seed)
        obs = self._stack.reset(preprocess_frame(raw_img, self.frame_size))
        return obs, {"game": self.game, "seed": self._last_seed, "steps": 0}

    def _is_player_dead(self, gvars: dict[str, Any]) -> bool | None:
        """Distinguish true player death from ViZDoom episode_timeout survival."""
        game_obj = getattr(self._backend, "game", None)
        is_dead_fn = getattr(game_obj, "is_player_dead", None)
        if callable(is_dead_fn):
            res = is_dead_fn()
            if isinstance(res, bool):
                return res
        if "DEATHCOUNT" in gvars and float(gvars["DEATHCOUNT"]) > 0.0:
            return True
        if "HEALTH" in gvars:
            return float(gvars["HEALTH"]) <= 0.0
        return None

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not isinstance(action, Integral) or isinstance(action, bool):
            raise ValueError(f"action must be an int, got {type(action).__name__}")
        chunk = action_to_chunk(int(action))
        tel = self._backend.step(chunk)
        self._steps += 1
        raw_img = self._backend.observe()
        obs = self._stack.append(preprocess_frame(raw_img, self.frame_size))
        gvars = tel.get("game_variables", {})
        if bool(tel["done"]):
            dead = self._is_player_dead(gvars)
            terminated = True if dead is None else dead
            truncated = not terminated
        else:
            terminated = False
            truncated = self._steps >= self.max_steps
        score = float(self._backend.episode_score())
        info = {
            "game": self.game,
            "seed": self._last_seed,
            "steps": self._steps,
            "score": score,
            "total_reward": float(tel["total_reward"]),
            "attack_tics": int(tel["attack_tics"]),
            "tics_elapsed": int(tel["tics_elapsed"]),
            "game_variables": gvars,
        }
        return obs, float(tel["reward"]), terminated, truncated, info

    def close(self) -> None:
        if hasattr(self._backend, "close"):
            self._backend.close()

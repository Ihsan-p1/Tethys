"""Unit tests for Tethys discrete action space and ViZDoom PPO environment wrapper."""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from tethys.actions import (
    DISCRETE_ACTIONS,
    action_to_chunk,
    build_chunk,
    spin_and_fire_action,
)
from tethys.env_ppo import (
    FrameStack,
    TethysDoomEnv,
    episode_seed,
    preprocess_frame,
)


class TestActions(unittest.TestCase):
    def test_discrete_actions_produce_valid_chunks(self) -> None:
        self.assertGreaterEqual(len(DISCRETE_ACTIONS), 7)
        for idx in range(len(DISCRETE_ACTIONS)):
            chunk = action_to_chunk(idx)
            self.assertTrue(chunk.parsed)
            self.assertEqual(len(chunk.steps), 6)

    def test_invalid_action_index_raises(self) -> None:
        with self.assertRaises(ValueError):
            action_to_chunk(-1)
        with self.assertRaises(ValueError):
            action_to_chunk(len(DISCRETE_ACTIONS))

    def test_action_index_types(self) -> None:
        self.assertEqual(action_to_chunk(np.int64(3)).steps, action_to_chunk(3).steps)
        for bad in (True, 3.0, np.float64(3.0)):
            with self.assertRaises(ValueError):
                action_to_chunk(bad)

    def test_build_chunk_rejects_bad_mouse(self) -> None:
        for bad in ((1.0, 2.0), (float("nan"), 0.0, 0.0), (0.0, float("inf"), 0.0)):
            with self.assertRaises(ValueError):
                build_chunk(bad, ())

    def test_missing_upstream_raises_file_not_found(self) -> None:
        with patch.dict(os.environ, {"GAMESCALING_ROOT": "no-such-dir"}):
            with self.assertRaisesRegex(FileNotFoundError, "GAMESCALING_ROOT.*upstream/"):
                action_to_chunk(0)

    def test_spin_and_fire_turns_and_attacks(self) -> None:
        chunk = spin_and_fire_action()
        self.assertNotEqual(chunk.mouse[0], 0.0)
        self.assertTrue(any("LB" in step for step in chunk.steps))


class TestPreprocessingAndStack(unittest.TestCase):
    def test_preprocess_frame_shape_and_dtype(self) -> None:
        img = Image.new("RGB", (640, 480), (120, 60, 30))
        arr = preprocess_frame(img, size=(84, 84))
        self.assertEqual(arr.shape, (84, 84))
        self.assertEqual(arr.dtype, np.uint8)

    def test_frame_stack_resets_and_rolls(self) -> None:
        fs = FrameStack(num_frames=4, frame_shape=(84, 84))
        f0 = np.full((84, 84), 10, dtype=np.uint8)
        f1 = np.full((84, 84), 20, dtype=np.uint8)
        obs0 = fs.reset(f0)
        self.assertEqual(obs0.shape, (4, 84, 84))
        self.assertTrue(np.all(obs0 == 10))
        obs1 = fs.append(f1)
        self.assertEqual(obs1.shape, (4, 84, 84))
        self.assertTrue(np.all(obs1[:3] == 10))
        self.assertTrue(np.all(obs1[3] == 20))

    def test_episode_seed_matches_upstream_defend_the_center(self) -> None:
        # Verified against Stage 3 smoke result.json for defend_the_center ep0
        self.assertEqual(episode_seed("defend_the_center", 0), 20261730)


class TestEnvWrapperWithMockBackend(unittest.TestCase):
    def test_reset_and_step_contract(self) -> None:
        fake_backend = MagicMock()
        fake_backend.observe.return_value = Image.new("RGB", (640, 480), (50, 50, 50))
        fake_backend.reset.return_value = Image.new("RGB", (640, 480), (40, 40, 40))
        fake_backend.step.return_value = {
            "reward": 1.0,
            "total_reward": 1.0,
            "attack_tics": 6,
            "displacement": 0.0,
            "tics_elapsed": 6,
            "game_variables": {"KILLCOUNT": 1.0, "HEALTH": 100.0, "AMMO2": 25.0},
            "done": False,
        }
        fake_backend.episode_score.return_value = 1.0

        env = TethysDoomEnv(game="defend_the_center", max_steps=10, _backend=fake_backend)
        obs, info = env.reset(seed=20261730)
        self.assertEqual(obs.shape, (4, 84, 84))
        self.assertEqual(info["seed"], 20261730)

        next_obs, reward, terminated, truncated, step_info = env.step(3)
        self.assertEqual(next_obs.shape, (4, 84, 84))
        self.assertAlmostEqual(reward, 1.0)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(step_info["steps"], 1)
        self.assertAlmostEqual(step_info["score"], 1.0)
        env.close()

    def test_non_square_frame_size_is_height_width(self) -> None:
        fake_backend = MagicMock()
        fake_backend.reset.return_value = Image.new("RGB", (640, 480))
        env = TethysDoomEnv(frame_size=(64, 84), _backend=fake_backend)
        obs, _ = env.reset(seed=1)
        self.assertEqual(obs.shape, (4, 64, 84))

    def test_non_positive_max_steps_raises(self) -> None:
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                TethysDoomEnv(max_steps=bad, _backend=MagicMock())

    def test_step_rejects_bool_and_float_accepts_np_int(self) -> None:
        fake_backend = MagicMock()
        fake_backend.reset.return_value = Image.new("RGB", (640, 480))
        fake_backend.observe.return_value = Image.new("RGB", (640, 480))
        fake_backend.step.return_value = {
            "reward": 0.0, "total_reward": 0.0, "attack_tics": 0, "tics_elapsed": 6, "done": False,
        }
        fake_backend.episode_score.return_value = 0.0
        env = TethysDoomEnv(_backend=fake_backend)
        env.reset(seed=1)
        for bad in (True, 3.9):
            with self.assertRaises(ValueError):
                env.step(bad)
        fake_backend.step.assert_not_called()
        env.step(np.int64(3))
        fake_backend.step.assert_called_once()

    def test_truncates_at_max_steps(self) -> None:
        fake_backend = MagicMock()
        fake_backend.reset.return_value = Image.new("RGB", (640, 480), (0, 0, 0))
        fake_backend.observe.return_value = Image.new("RGB", (640, 480), (0, 0, 0))
        fake_backend.step.return_value = {
            "reward": 0.0,
            "total_reward": 0.0,
            "attack_tics": 0,
            "displacement": 0.0,
            "tics_elapsed": 12,
            "game_variables": {"KILLCOUNT": 0.0, "HEALTH": 100.0, "AMMO2": 26.0},
            "done": False,
        }
        fake_backend.episode_score.return_value = 0.0

        env = TethysDoomEnv(game="defend_the_center", max_steps=2, _backend=fake_backend)
        env.reset(seed=123)
        _, _, term1, trunc1, _ = env.step(0)
        _, _, term2, trunc2, _ = env.step(0)
        self.assertFalse(term1)
        self.assertFalse(trunc1)
        self.assertFalse(term2)
        self.assertTrue(trunc2)
        env.close()

    def test_survival_timeout_sets_truncated_not_terminated(self) -> None:
        fake_backend = MagicMock()
        fake_backend.reset.return_value = Image.new("RGB", (640, 480), (0, 0, 0))
        fake_backend.observe.return_value = Image.new("RGB", (640, 480), (0, 0, 0))
        fake_backend.step.return_value = {
            "reward": 0.0,
            "total_reward": 5.0,
            "attack_tics": 0,
            "displacement": 0.0,
            "tics_elapsed": 2090,
            "game_variables": {"KILLCOUNT": 5.0, "DEATHCOUNT": 0.0, "HEALTH": 100.0},
            "done": True,
        }
        fake_backend.episode_score.return_value = 5.0

        env = TethysDoomEnv(game="defend_the_center", max_steps=350, _backend=fake_backend)
        env.reset(seed=123)
        _, _, terminated, truncated, _ = env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        env.close()

    def test_player_death_sets_terminated_not_truncated(self) -> None:
        fake_backend = MagicMock()
        fake_backend.reset.return_value = Image.new("RGB", (640, 480), (0, 0, 0))
        fake_backend.observe.return_value = Image.new("RGB", (640, 480), (0, 0, 0))
        fake_backend.step.return_value = {
            "reward": -1.0,
            "total_reward": 2.0,
            "attack_tics": 0,
            "displacement": 0.0,
            "tics_elapsed": 600,
            "game_variables": {"KILLCOUNT": 3.0, "DEATHCOUNT": 1.0, "HEALTH": 0.0},
            "done": True,
        }
        fake_backend.episode_score.return_value = 2.0

        env = TethysDoomEnv(game="defend_the_center", max_steps=350, _backend=fake_backend)
        env.reset(seed=123)
        _, _, terminated, truncated, _ = env.step(0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        env.close()


if __name__ == "__main__":
    unittest.main()

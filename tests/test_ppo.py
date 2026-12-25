"""Unit tests for CleanRL-style CNN + PPO training module."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from tethys.ppo import (
    ActorCriticCNN,
    PPOConfig,
    build_arg_parser,
    compute_gae,
    load_checkpoint,
    ppo_update,
    save_checkpoint,
    train_ppo,
)


class FakeDoomEnv:
    """Lightweight single-environment stub matching the TethysDoomEnv contract."""

    def __init__(
        self,
        num_actions: int = 7,
        in_channels: int = 4,
        episode_len: int = 5,
        truncate_at_limit: bool = False,
    ) -> None:
        self.num_actions = num_actions
        self.in_channels = in_channels
        self.episode_len = episode_len
        self.truncate_at_limit = truncate_at_limit
        self._step_count = 0
        self._episode_count = 0
        self.closed = False
        self.rng = np.random.default_rng(0)

    def _make_obs(self, value: int) -> np.ndarray:
        return np.full((self.in_channels, 84, 84), value % 256, dtype=np.uint8)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, int]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._step_count = 0
        self._episode_count += 1
        return self._make_obs(10 + self._episode_count), {"seed": int(seed or 0)}

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, float]]:
        self._step_count += 1
        done_by_len = self._step_count >= self.episode_len
        terminated = done_by_len and not self.truncate_at_limit
        truncated = done_by_len and self.truncate_at_limit
        reward = 1.0 if action == 0 else -0.1
        obs = self._make_obs(50 + self._step_count * 7 + action)
        return obs, reward, terminated, truncated, {"steps": float(self._step_count)}

    def close(self) -> None:
        self.closed = True


class TestPPOConfigAndDecoupling(unittest.TestCase):
    def test_defaults_match_rtx3050_profile(self) -> None:
        cfg = PPOConfig()
        self.assertEqual(cfg.game, "defend_the_center")
        self.assertEqual(cfg.total_timesteps, 100_000)
        self.assertEqual(cfg.rollout_steps, 128)
        self.assertEqual(cfg.num_epochs, 4)
        self.assertEqual(cfg.minibatch_size, 32)
        self.assertAlmostEqual(cfg.learning_rate, 2.5e-4)
        self.assertAlmostEqual(cfg.gamma, 0.99)
        self.assertAlmostEqual(cfg.gae_lambda, 0.95)
        self.assertAlmostEqual(cfg.clip_coef, 0.2)
        self.assertAlmostEqual(cfg.ent_coef, 0.01)
        self.assertAlmostEqual(cfg.vf_coef, 0.5)
        self.assertAlmostEqual(cfg.max_grad_norm, 0.5)
        self.assertEqual(cfg.seed, 42)
        self.assertEqual(cfg.max_steps, 350)

    def test_import_does_not_load_vizdoom(self) -> None:
        import subprocess  # noqa: PLC0415

        code = "import sys, tethys.ppo; assert 'vizdoom' not in sys.modules"
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TestActorCriticCNN(unittest.TestCase):
    def test_shapes_and_uint8_normalization(self) -> None:
        torch.manual_seed(7)
        model = ActorCriticCNN(num_actions=7, in_channels=4)

        obs_u8 = torch.full((3, 4, 84, 84), 255, dtype=torch.uint8)
        obs_f32 = torch.ones((3, 4, 84, 84), dtype=torch.float32)

        logits_u8, value_u8 = model(obs_u8)
        logits_f32, value_f32 = model(obs_f32)

        self.assertEqual(logits_u8.shape, (3, 7))
        self.assertEqual(value_u8.shape, (3,))
        self.assertTrue(torch.equal(logits_u8, logits_f32))
        self.assertTrue(torch.equal(value_u8, value_f32))

        val = model.get_value(obs_u8)
        self.assertEqual(val.shape, (3,))
        self.assertTrue(torch.equal(val, value_u8))

        action, log_prob, entropy, value = model.get_action_and_value(obs_u8)
        self.assertEqual(action.shape, (3,))
        self.assertEqual(log_prob.shape, (3,))
        self.assertEqual(entropy.shape, (3,))
        self.assertEqual(value.shape, (3,))
        self.assertTrue(torch.all((action >= 0) & (action < 7)))

        # Passing the sampled action yields identical log_prob.
        _, log_prob_same, _, _ = model.get_action_and_value(obs_u8, action=action)
        self.assertTrue(torch.allclose(log_prob, log_prob_same))

        greedy = model.act_greedy(obs_u8)
        self.assertEqual(greedy.shape, (3,))
        self.assertTrue(torch.equal(greedy, torch.argmax(logits_u8, dim=-1)))

    def test_orthogonal_initialization(self) -> None:
        torch.manual_seed(123)
        model = ActorCriticCNN(num_actions=7, in_channels=4)

        # Critic head (1 x 512) has orthogonal gain 1.0 -> row L2 norm == 1.0.
        critic_norm = torch.linalg.norm(model.critic.weight, dim=1)
        self.assertTrue(torch.allclose(critic_norm, torch.ones_like(critic_norm), atol=1e-5))
        self.assertTrue(torch.all(model.critic.bias == 0.0))

        # Actor head (7 x 512) has orthogonal gain 0.01 -> row L2 norm == 0.01.
        actor_gram = model.actor.weight @ model.actor.weight.T
        expected_actor = (0.01**2) * torch.eye(7)
        self.assertTrue(torch.allclose(actor_gram, expected_actor, atol=1e-6))
        self.assertTrue(torch.all(model.actor.bias == 0.0))

        # First conv layer (32 x 4*8*8) has orthogonal gain sqrt(2).
        conv0_w = model.network[0].weight.reshape(32, -1)
        conv0_gram = conv0_w @ conv0_w.T
        expected_conv0 = 2.0 * torch.eye(32)
        self.assertTrue(torch.allclose(conv0_gram, expected_conv0, atol=1e-4))
        self.assertTrue(torch.all(model.network[0].bias == 0.0))

        # Hidden linear layer (512 x 3136) has orthogonal gain sqrt(2).
        fc_w = model.network[7].weight
        fc_gram = fc_w @ fc_w.T
        expected_fc = 2.0 * torch.eye(512)
        self.assertTrue(torch.allclose(fc_gram, expected_fc, atol=1e-3))
        self.assertTrue(torch.all(model.network[7].bias == 0.0))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            ActorCriticCNN(num_actions=0)
        with self.assertRaises(ValueError):
            ActorCriticCNN(num_actions=7, in_channels=0)

        model = ActorCriticCNN(num_actions=7, in_channels=4)
        with self.assertRaises(ValueError):
            model.get_value(torch.zeros((4, 84, 84)))
        with self.assertRaises(ValueError):
            model.get_value(torch.zeros((1, 3, 84, 84)))
        with self.assertRaises(ValueError):
            model.get_value(torch.zeros((1, 4, 64, 64)))
        with self.assertRaises(TypeError):
            model.get_value(torch.zeros((1, 4, 84, 84), dtype=torch.int64))


class TestComputeGAE(unittest.TestCase):
    def test_hand_calculated_non_terminal_bootstrap(self) -> None:
        rewards = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        values = torch.tensor([0.5, 1.0, 1.5], dtype=torch.float32)
        dones = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
        gamma = 0.9
        lam = 0.8
        next_value = 0.5
        next_done = 0.0

        # Backward pass by hand:
        # t=2: d2 = 3.0 + 0.9 * 0.5 * 1 - 1.5 = 1.95; A2 = 1.95
        # t=1: d1 = 2.0 + 0.9 * 1.5 * 1 - 1.0 = 2.35; A1 = 2.35 + 0.9 * 0.8 * 1 * 1.95 = 3.754
        # t=0: d0 = 1.0 + 0.9 * 1.0 * 1 - 0.5 = 1.40; A0 = 1.40 + 0.9 * 0.8 * 1 * 3.754 = 4.10288
        d2 = 3.0 + gamma * next_value - 1.5
        a2 = d2
        d1 = 2.0 + gamma * 1.5 - 1.0
        a1 = d1 + gamma * lam * a2
        d0 = 1.0 + gamma * 1.0 - 0.5
        a0 = d0 + gamma * lam * a1
        expected_adv = torch.tensor([a0, a1, a2], dtype=torch.float32)
        expected_ret = expected_adv + values

        adv, ret = compute_gae(rewards, values, dones, next_value, next_done, gamma, lam)
        self.assertTrue(torch.allclose(adv, expected_adv, atol=1e-6))
        self.assertTrue(torch.allclose(ret, expected_ret, atol=1e-6))

    def test_hand_calculated_terminal_and_mid_episode_done(self) -> None:
        rewards = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        values = torch.tensor([0.5, 1.0, 1.5], dtype=torch.float32)
        # dones[1] = 1.0 means step 0 ended an episode; next_done = 1.0 means step 2 ended an episode.
        dones = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
        gamma = 0.99
        lam = 0.95

        # next_value=999.0 must be completely ignored because next_done=1.0.
        # t=2: d2 = 3.0 - 1.5 = 1.5; A2 = 1.5
        # t=1: d1 = 2.0 + 0.99 * 1.5 - 1.0 = 2.485; A1 = 2.485 + 0.99 * 0.95 * 1.5
        # t=0: dones[1]=1.0 cuts bootstrap -> d0 = 1.0 - 0.5 = 0.5; A0 = 0.5
        a2 = 3.0 - 1.5
        a1 = (2.0 + gamma * 1.5 - 1.0) + gamma * lam * a2
        a0 = 1.0 - 0.5
        expected_adv = torch.tensor([a0, a1, a2], dtype=torch.float32)

        adv, ret = compute_gae(rewards, values, dones, 999.0, 1.0, gamma, lam)
        self.assertTrue(torch.allclose(adv, expected_adv, atol=1e-6))
        self.assertTrue(torch.allclose(ret, expected_adv + values, atol=1e-6))

    def test_shape_mismatch_raises(self) -> None:
        r = torch.zeros(4)
        v = torch.zeros(3)
        d = torch.zeros(4)
        with self.assertRaises(ValueError):
            compute_gae(r, v, d, 0.0, 0.0, 0.99, 0.95)
        with self.assertRaises(ValueError):
            compute_gae(torch.zeros((2, 2)), torch.zeros((2, 2)), torch.zeros((2, 2)), 0.0, 0.0, 0.99, 0.95)


class TestPPOUpdate(unittest.TestCase):
    def test_update_changes_weights_and_improves_advantageous_action(self) -> None:
        torch.manual_seed(0)
        model = ActorCriticCNN(num_actions=5, in_channels=4)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-5)

        obs = torch.randint(0, 255, (16, 4, 84, 84), dtype=torch.uint8)
        actions = torch.zeros(16, dtype=torch.long)
        # Positive advantage on action 0 for first half, negative for second half with action 1.
        actions[8:] = 1
        advantages = torch.cat([torch.ones(8), -torch.ones(8)])
        returns = torch.cat([torch.full((8,), 2.0), torch.full((8,), -1.0)])

        def prob_action0() -> float:
            with torch.no_grad():
                return torch.softmax(model(obs)[0], dim=-1)[:, 0].mean().item()

        before_prob = prob_action0()
        with torch.no_grad():
            _, old_log_probs, _, _ = model.get_action_and_value(obs, actions)
            before_weight = model.actor.weight.clone()
            before_vloss = 0.5 * ((model.get_value(obs) - returns) ** 2).mean().item()

        cfg = PPOConfig(rollout_steps=16, num_epochs=4, minibatch_size=8, clip_coef=0.2)
        metrics = ppo_update(model, optimizer, obs, actions, old_log_probs, returns, advantages, cfg)

        for key in ("policy_loss", "value_loss", "entropy", "approx_kl"):
            self.assertIn(key, metrics)
            self.assertTrue(math.isfinite(metrics[key]), f"{key} is not finite: {metrics[key]}")

        self.assertFalse(torch.equal(before_weight, model.actor.weight))
        with torch.no_grad():
            after_vloss = 0.5 * ((model.get_value(obs) - returns) ** 2).mean().item()
        self.assertLess(after_vloss, before_vloss)
        self.assertGreater(prob_action0(), before_prob)

    def test_clipped_ratio_gives_no_policy_gradient(self) -> None:
        torch.manual_seed(2)
        model = ActorCriticCNN(num_actions=4, in_channels=4)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        obs = torch.randint(0, 255, (1, 4, 84, 84), dtype=torch.uint8)
        actions = torch.tensor([1])
        with torch.no_grad():
            _, new_lp, _, _ = model.get_action_and_value(obs, actions)
        before = model.actor.weight.detach().clone()
        cfg = PPOConfig(num_epochs=1, minibatch_size=1, ent_coef=0.0, vf_coef=0.0)
        # ratio = e^5 with a positive advantage: the clipped branch wins.
        metrics = ppo_update(model, optimizer, obs, actions, new_lp - 5.0, torch.zeros(1), torch.ones(1), cfg)
        self.assertAlmostEqual(metrics["policy_loss"], -1.2, places=5)
        self.assertTrue(torch.equal(before, model.actor.weight))

    def test_2d_inputs_are_rejected(self) -> None:
        model = ActorCriticCNN(num_actions=4, in_channels=4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        obs = torch.zeros((4, 4, 84, 84), dtype=torch.uint8)
        good = [torch.zeros(4, dtype=torch.long), torch.zeros(4), torch.zeros(4), torch.zeros(4)]
        for i in range(4):
            for bad in (good[i].reshape(4, 1), good[i][:3]):
                args = list(good)
                args[i] = bad
                with self.assertRaises(ValueError):
                    ppo_update(model, optimizer, obs, *args, PPOConfig())

    def test_minibatch_size_one_has_no_nan(self) -> None:
        torch.manual_seed(1)
        model = ActorCriticCNN(num_actions=4, in_channels=4)
        optimizer = torch.optim.Adam(model.parameters(), lr=2.5e-4, eps=1e-5)
        obs = torch.randint(0, 255, (3, 4, 84, 84), dtype=torch.uint8)
        actions = torch.tensor([0, 1, 2], dtype=torch.long)
        with torch.no_grad():
            _, old_log_probs, _, _ = model.get_action_and_value(obs, actions)
        returns = torch.tensor([1.0, 0.5, -0.5])
        advantages = torch.tensor([0.5, 0.0, -0.5])

        cfg = PPOConfig(rollout_steps=3, num_epochs=1, minibatch_size=1)
        metrics = ppo_update(model, optimizer, obs, actions, old_log_probs, returns, advantages, cfg)
        for val in metrics.values():
            self.assertTrue(math.isfinite(val))


class TestCheckpointing(unittest.TestCase):
    def test_round_trip_exact_logits(self) -> None:
        torch.manual_seed(42)
        model = ActorCriticCNN(num_actions=7, in_channels=4)
        cfg = PPOConfig(total_timesteps=500, seed=99)
        metadata = {"global_step": 256, "best_score": 3.5}

        sample_obs = torch.randint(0, 255, (2, 4, 84, 84), dtype=torch.uint8)
        with torch.no_grad():
            orig_logits, orig_values = model(sample_obs)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "nested" / "model.pt"
            save_checkpoint(ckpt_path, model, cfg, metadata)
            self.assertTrue(ckpt_path.exists())

            loaded_model, loaded_cfg, loaded_meta = load_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(loaded_model.num_actions, 7)
            self.assertEqual(loaded_model.in_channels, 4)
            self.assertEqual(loaded_cfg, cfg)
            self.assertEqual(loaded_meta, metadata)

            with torch.no_grad():
                loaded_logits, loaded_values = loaded_model(sample_obs)
            self.assertTrue(torch.equal(orig_logits, loaded_logits))
            self.assertTrue(torch.equal(orig_values, loaded_values))

    def test_none_metadata_and_unknown_config_key(self) -> None:
        model = ActorCriticCNN(num_actions=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = save_checkpoint(Path(tmp) / "m.pt", model, PPOConfig())
            payload = torch.load(path, weights_only=True)
            payload["metadata"] = None
            torch.save(payload, path)
            self.assertEqual(load_checkpoint(path)[2], {})
            payload["config"]["bogus"] = 1
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "bogus"):
                load_checkpoint(path)

    def test_failed_save_keeps_old_checkpoint(self) -> None:
        model = ActorCriticCNN(num_actions=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = save_checkpoint(Path(tmp) / "m.pt", model, PPOConfig())
            old = path.read_bytes()

            def partial_write(_obj, target):
                Path(target).write_bytes(b"partial")
                raise OSError("disk full")

            with patch("tethys.ppo.torch.save", side_effect=partial_write):
                with self.assertRaises(OSError):
                    save_checkpoint(path, model, PPOConfig())
            self.assertEqual(path.read_bytes(), old)
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_invalid_checkpoint_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad.pt"
            torch.save({"only_key": 1}, bad_path)
            with self.assertRaises(ValueError):
                load_checkpoint(bad_path, device="cpu")


class TestTrainPPOEndToEnd(unittest.TestCase):
    def test_two_updates_on_fake_env(self) -> None:
        cfg = PPOConfig(
            total_timesteps=16,
            rollout_steps=8,
            num_epochs=2,
            minibatch_size=4,
            seed=11,
        )
        created: list[FakeDoomEnv] = []

        def env_factory() -> FakeDoomEnv:
            env = FakeDoomEnv(num_actions=7, in_channels=4, episode_len=5, truncate_at_limit=False)
            created.append(env)
            return env

        with tempfile.TemporaryDirectory() as tmp:
            summary = train_ppo(env_factory, cfg, tmp, device="cpu")
            self.assertTrue(created[0].closed)
            self.assertEqual(summary["num_updates"], 2)
            self.assertEqual(summary["global_step"], 16)
            self.assertGreaterEqual(summary["episodes"], 3)

            best_path = Path(tmp) / "best_model.pt"
            final_path = Path(tmp) / "final_model.pt"
            log_path = Path(tmp) / "train_log.jsonl"
            self.assertTrue(best_path.exists())
            self.assertTrue(final_path.exists())
            self.assertTrue(log_path.exists())

            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            for row in rows:
                for key in ("update", "global_step", "policy_loss", "value_loss", "entropy", "approx_kl"):
                    self.assertIn(key, row)
                    self.assertTrue(math.isfinite(row[key]))

            loaded, loaded_cfg, _ = load_checkpoint(final_path, device="cpu")
            self.assertEqual(loaded.num_actions, 7)
            self.assertEqual(loaded_cfg, cfg)

    def test_bad_update_config_fails_before_env(self) -> None:
        for bad in ({"num_epochs": 0}, {"minibatch_size": 0}):
            factory = MagicMock()
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    train_ppo(factory, PPOConfig(**bad), tmp, device="cpu")
            factory.assert_not_called()

    def test_reused_output_dir_drops_stale_best(self) -> None:
        cfg = PPOConfig(total_timesteps=4, rollout_steps=4, num_epochs=1, minibatch_size=4)
        with tempfile.TemporaryDirectory() as tmp:
            stale = Path(tmp) / "best_model.pt"
            stale.write_bytes(b"stale")
            train_ppo(lambda: FakeDoomEnv(episode_len=100), cfg, tmp, device="cpu")
            self.assertEqual(load_checkpoint(stale)[2]["episodes"], 0)

    def test_truncated_episode_bootstraps_from_terminal_obs(self) -> None:
        cfg = PPOConfig(
            total_timesteps=4,
            rollout_steps=4,
            num_epochs=1,
            minibatch_size=4,
            gamma=0.9,
            gae_lambda=0.0,
            seed=5,
        )
        captured: dict[str, torch.Tensor] = {}
        orig_gae = compute_gae

        def spy_gae(rewards, values, dones, next_value, next_done, gamma, gae_lambda):
            captured["rewards"] = rewards.clone()
            captured["dones"] = dones.clone()
            captured["next_done"] = torch.tensor(float(next_done))
            return orig_gae(rewards, values, dones, next_value, next_done, gamma, gae_lambda)

        sentinel_bootstrap = 10.0

        def env_factory() -> FakeDoomEnv:
            # Truncates on step 2 (index 1).
            return FakeDoomEnv(num_actions=1, in_channels=4, episode_len=2, truncate_at_limit=True)

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch(
                    "tethys.ppo.ActorCriticCNN.get_value",
                    return_value=torch.tensor([sentinel_bootstrap]),
                ) as mock_value,
                patch("tethys.ppo.compute_gae", side_effect=spy_gae),
            ):
                train_ppo(env_factory, cfg, tmp, device="cpu")

        # Raw reward for action 0 is 1.0; truncated steps (indices 1 and 3) must add gamma * 10.0 = 9.0.
        expected_rewards = torch.tensor([1.0, 10.0, 1.0, 10.0], dtype=torch.float32)
        expected_dones = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
        self.assertTrue(torch.allclose(captured["rewards"], expected_rewards, atol=1e-5))
        self.assertTrue(torch.allclose(captured["dones"], expected_dones, atol=1e-5))
        self.assertAlmostEqual(float(captured["next_done"].item()), 1.0)
        # Terminal obs after step 2 with action 0 is filled with 64; post-reset obs is not.
        seen = [c.args[0].unique().tolist() for c in mock_value.call_args_list]
        self.assertEqual(seen[:2], [[64], [64]])


class TestCLIParser(unittest.TestCase):
    def test_parses_expected_flags(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            "--game battle1 --total-timesteps 2048 --output-dir runs/test_ppo "
            "--seed 7 --device cpu".split()
        )
        self.assertEqual(args.game, "battle1")
        self.assertEqual(args.total_timesteps, 2048)
        self.assertEqual(args.output_dir, "runs/test_ppo")
        self.assertEqual(args.seed, 7)
        self.assertEqual(args.device, "cpu")


if __name__ == "__main__":
    unittest.main()

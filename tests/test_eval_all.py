"""Unit tests for paired evaluation harness and table aggregation."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from tethys.env_ppo import TethysDoomEnv
from tethys.eval_all import (
    EpisodeRecord,
    load_upstream_results,
    main,
    make_ppo_policy,
    run_discrete_episode,
    run_spin_and_fire_episode,
    summarize_table,
)


class TestEvalAll(unittest.TestCase):
    def test_run_discrete_episode_counts_attacks_and_score(self) -> None:
        fake = MagicMock()
        fake.reset.return_value = Image.new("RGB", (640, 480), (10, 10, 10))
        fake.observe.return_value = Image.new("RGB", (640, 480), (10, 10, 10))
        fake.step.side_effect = [
            {"reward": 0.0, "total_reward": 0.0, "attack_tics": 6, "tics_elapsed": 6, "done": False},
            {"reward": 1.0, "total_reward": 1.0, "attack_tics": 0, "tics_elapsed": 12, "done": True},
        ]
        fake.episode_score.return_value = 1.0

        env = TethysDoomEnv(game="defend_the_center", max_steps=10, _backend=fake)
        rec = run_discrete_episode(env, lambda _o, _s: 3, agent_name="dummy", episode_index=0)
        self.assertEqual(rec.seed, 20261730)
        self.assertEqual(rec.steps, 2)
        self.assertEqual(rec.attack_steps, 1)
        self.assertAlmostEqual(rec.score, 1.0)

    def test_spin_and_fire_episode_uses_same_seed_and_stops(self) -> None:
        fake = MagicMock()
        fake.done = False
        fake.step.return_value = {"reward": 1.0, "attack_tics": 6, "done": False}
        fake.episode_score.return_value = 3.0

        rec = run_spin_and_fire_episode("defend_the_center", 0, max_steps=3, _backend=fake)
        self.assertEqual(rec.agent, "spin_and_fire")
        self.assertEqual(rec.seed, 20261730)
        self.assertEqual(rec.steps, 3)
        self.assertEqual(rec.attack_steps, 3)
        self.assertAlmostEqual(rec.score, 3.0)

    def test_load_upstream_results_reads_result_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "defend_the_center" / "run1" / "result.json"
            p.parent.mkdir(parents=True)
            p.write_text(
                json.dumps(
                    {
                        "game": "defend_the_center",
                        "episode_index": 0,
                        "seed": 20261730,
                        "agent": {"model": "gamescaling_08b_q4"},
                        "metrics": {
                            "game": {"score": 2.0},
                            "steps": 50,
                            "action": {"attack_steps": 22},
                            "latency": {"mean_ms": 2243.9},
                        },
                        "timing": {"wall_s": 117.8},
                    }
                ),
                encoding="utf-8",
            )
            recs = load_upstream_results(Path(tmp), "gamescaling_08b_q4")
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].score, 2.0)
            self.assertEqual(recs[0].seed, 20261730)

    def test_load_upstream_results_filters_dedups_and_skips_bad(self) -> None:
        def write(root: Path, name: str, game: str, score: float, mtime: int) -> None:
            p = root / name / "result.json"
            p.parent.mkdir(parents=True)
            p.write_text(
                json.dumps({
                    "game": game, "episode_index": 0, "seed": 1,
                    "agent": {"model": "m"}, "metrics": {"game": {"score": score}},
                }),
                encoding="utf-8",
            )
            os.utime(p, (mtime, mtime))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "a_new", "battle1", 7.0, 2000)
            write(root, "b_old", "battle1", 1.0, 1000)
            write(root, "c_other", "defend_the_center", 3.0, 1000)
            (root / "d_bad").mkdir()
            (root / "d_bad" / "result.json").write_text("{not json", encoding="utf-8")
            err = io.StringIO()
            with redirect_stderr(err):
                recs = load_upstream_results(root, "m", games=["battle1"])
            self.assertEqual([(r.game, r.score) for r in recs], [("battle1", 7.0)])
            self.assertIn("d_bad", err.getvalue())

    def test_make_ppo_policy_rejects_action_count_mismatch(self) -> None:
        from tethys.ppo import ActorCriticCNN

        with self.assertRaises(ValueError):
            make_ppo_policy(ActorCriticCNN(num_actions=5), expected_num_actions=9)

    def test_spin_and_fire_rejects_non_positive_max_steps(self) -> None:
        with self.assertRaises(ValueError):
            run_spin_and_fire_episode("defend_the_center", 0, max_steps=0, _backend=MagicMock())

    def test_main_reuses_spin_backend_and_warns_on_no_match(self) -> None:
        fake = MagicMock()
        fake.reset.return_value = Image.new("RGB", (640, 480))
        fake.observe.return_value = Image.new("RGB", (640, 480))
        fake.step.return_value = {
            "reward": 0.0, "total_reward": 0.0, "attack_tics": 0, "tics_elapsed": 6, "done": True,
        }
        fake.done = False
        fake.episode_score.return_value = 0.0
        out, err = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch(
                    "tethys.eval_all.TethysDoomEnv",
                    side_effect=lambda **kw: TethysDoomEnv(**kw, _backend=fake),
                ),
                patch("tethys.eval_all._make_spin_backend", return_value=fake) as make_spin,
                redirect_stdout(out),
                redirect_stderr(err),
            ):
                main(["--games", "battle1", "--episodes", "2", "--gamescaling-runs", tmp])
        make_spin.assert_called_once_with("battle1")
        fake.close.assert_called()
        self.assertIn("gamescaling_08b_q4_h5_e5", err.getvalue())
        self.assertIn("--gamescaling-label", err.getvalue())

    def test_summarize_table_formats_markdown(self) -> None:
        md = summarize_table(
            [
                EpisodeRecord("random", "battle1", 0, 1, 2.0, 50, 40, 4.0, 0.1),
                EpisodeRecord("random", "battle1", 1, 2, 4.0, 50, 42, 4.2, 0.1),
            ]
        )
        self.assertIn("| `battle1` | `random` | 2 | 3.00 |", md)

    def test_make_ppo_policy_integration_with_checkpoint(self) -> None:
        try:
            from tethys.ppo import ActorCriticCNN, PPOConfig, load_checkpoint, save_checkpoint
        except ImportError:
            self.skipTest("torch not installed in this interpreter")

        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "m.pt"
            model = ActorCriticCNN(num_actions=9, in_channels=4)
            save_checkpoint(ckpt, model, PPOConfig())
            loaded, _, _ = load_checkpoint(ckpt, device="cpu")
            policy = make_ppo_policy(loaded, device="cpu")
            obs = np.zeros((4, 84, 84), dtype=np.uint8)
            action = policy(obs, 0)
            self.assertIsInstance(action, int)
            self.assertGreaterEqual(action, 0)
            self.assertLess(action, 9)


if __name__ == "__main__":
    unittest.main()

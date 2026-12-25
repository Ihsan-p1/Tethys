"""Paired ViZDoom evaluation comparing Random, Spin-and-Fire floor, PPO, and GameScaling."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .actions import DISCRETE_ACTIONS, _ensure_upstream_path, spin_and_fire_action
from .env_ppo import TethysDoomEnv, episode_seed


@dataclass(frozen=True)
class EpisodeRecord:
    agent: str
    game: str
    episode: int
    seed: int
    score: float
    steps: int
    attack_steps: int
    wall_s: float
    mean_latency_ms: float


def run_discrete_episode(
    env: TethysDoomEnv,
    policy_fn: Callable[[np.ndarray, int], int],
    *,
    agent_name: str,
    episode_index: int,
) -> EpisodeRecord:
    """Run one deterministic episode using a discrete action policy."""
    seed = episode_seed(env.game, episode_index)
    obs, _ = env.reset(seed=seed)
    t0 = time.perf_counter()
    latencies: list[float] = []
    attack_steps = 0
    last_info: dict[str, Any] = {"score": 0.0, "steps": 0}
    step_idx = 0
    while True:
        ts = time.perf_counter()
        action = int(policy_fn(obs, step_idx))
        latencies.append((time.perf_counter() - ts) * 1000.0)
        obs, _, terminated, truncated, info = env.step(action)
        if info.get("attack_tics", 0) > 0:
            attack_steps += 1
        last_info = info
        step_idx += 1
        if terminated or truncated:
            break
    wall_s = time.perf_counter() - t0
    return EpisodeRecord(
        agent=agent_name,
        game=env.game,
        episode=episode_index,
        seed=seed,
        score=float(last_info["score"]),
        steps=int(last_info["steps"]),
        attack_steps=attack_steps,
        wall_s=round(wall_s, 3),
        mean_latency_ms=round(statistics.mean(latencies) if latencies else 0.0, 3),
    )


def run_spin_and_fire_episode(
    game: str,
    episode_index: int,
    *,
    max_steps: int | None = None,
    _backend: Any | None = None,
) -> EpisodeRecord:
    """Run the scripted spin-and-fire floor directly on upstream VizDoomEnv."""
    seed = episode_seed(game, episode_index)
    if _backend is not None:
        backend = _backend
        budget = int(max_steps or 350)
    else:
        _ensure_upstream_path()
        from vizdoom_arena.env import VizDoomEnv  # noqa: PLC0415
        from vizdoom_arena.games import get_game  # noqa: PLC0415

        spec = get_game(game)
        budget = int(max_steps or spec.max_steps)
        backend = VizDoomEnv(spec, resolution=(640, 480), clock_mode="pdq")

    chunk = spin_and_fire_action()
    t0 = time.perf_counter()
    steps = 0
    attack_steps = 0
    try:
        backend.reset(seed=seed)
        while steps < budget and not backend.done:
            tel = backend.step(chunk)
            steps += 1
            if tel.get("attack_tics", 0) > 0:
                attack_steps += 1
            if tel.get("done"):
                break
        score = float(backend.episode_score())
    finally:
        if _backend is None and hasattr(backend, "close"):
            backend.close()
    wall_s = time.perf_counter() - t0
    return EpisodeRecord(
        agent="spin_and_fire",
        game=game,
        episode=episode_index,
        seed=seed,
        score=score,
        steps=steps,
        attack_steps=attack_steps,
        wall_s=round(wall_s, 3),
        mean_latency_ms=0.0,
    )


def load_upstream_results(runs_root: Path, agent_label: str) -> list[EpisodeRecord]:
    """Import already-measured GameScaling upstream `result.json` episodes."""
    records: list[EpisodeRecord] = []
    if not runs_root.exists():
        return records
    for path in sorted(runs_root.rglob("result.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        model = (data.get("agent") or {}).get("model")
        if model != agent_label:
            continue
        metrics = data.get("metrics") or {}
        game_m = metrics.get("game") or {}
        action_m = metrics.get("action") or {}
        lat_m = metrics.get("latency") or {}
        timing = data.get("timing") or {}
        records.append(
            EpisodeRecord(
                agent=agent_label,
                game=str(data["game"]),
                episode=int(data["episode_index"]),
                seed=int(data["seed"]),
                score=float(game_m.get("score", 0.0)),
                steps=int(metrics.get("steps", 0)),
                attack_steps=int(action_m.get("attack_steps", 0)),
                wall_s=round(float(timing.get("wall_s", 0.0)), 3),
                mean_latency_ms=round(float(lat_m.get("mean_ms", 0.0)), 3),
            )
        )
    return records


def summarize_table(records: list[EpisodeRecord]) -> str:
    """Format paired episode records into a Markdown comparison table."""
    grouped: dict[tuple[str, str], list[EpisodeRecord]] = {}
    for r in records:
        grouped.setdefault((r.game, r.agent), []).append(r)

    lines = [
        "| Map | Agent | Episodes | Mean Score | Mean Steps | Mean Attack Steps | Mean Latency (ms) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (game, agent), grp in sorted(grouped.items()):
        mean_score = statistics.mean(x.score for x in grp)
        mean_steps = statistics.mean(x.steps for x in grp)
        mean_atk = statistics.mean(x.attack_steps for x in grp)
        mean_lat = statistics.mean(x.mean_latency_ms for x in grp)
        lines.append(
            f"| `{game}` | `{agent}` | {len(grp)} | {mean_score:.2f} | {mean_steps:.1f} | {mean_atk:.1f} | {mean_lat:.1f} |"
        )
    return "\n".join(lines)


def make_ppo_policy(model: Any, device: str = "cpu") -> Callable[[np.ndarray, int], int]:
    """Adapt a batched PyTorch ActorCriticCNN into a single-obs policy callable."""
    import torch  # noqa: PLC0415

    torch_device = torch.device(device)

    def _policy(obs: np.ndarray, _step_idx: int) -> int:
        obs_t = torch.as_tensor(obs, device=torch_device).unsqueeze(0)
        return int(model.act_greedy(obs_t).item())

    return _policy


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paired ViZDoom evaluation for Tethys.")
    ap.add_argument("--games", nargs="+", default=["defend_the_center", "battle1"])
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=350)
    ap.add_argument("--ppo-checkpoint", type=Path, default=None)
    ap.add_argument("--gamescaling-runs", type=Path, default=None)
    ap.add_argument("--gamescaling-label", default="gamescaling_08b_q4")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    records: list[EpisodeRecord] = []

    ppo_policy = None
    if args.ppo_checkpoint is not None:
        from .ppo import load_checkpoint  # noqa: PLC0415

        ppo_model, _, _ = load_checkpoint(args.ppo_checkpoint, device="cpu")
        ppo_model.eval()
        ppo_policy = make_ppo_policy(ppo_model, device="cpu")

    for game in args.games:
        env = TethysDoomEnv(game=game, max_steps=args.max_steps)
        try:
            for ep in range(args.episodes):
                rng = np.random.default_rng(episode_seed(game, ep))
                records.append(
                    run_discrete_episode(
                        env,
                        lambda _obs, _s, r=rng: int(r.integers(0, len(DISCRETE_ACTIONS))),
                        agent_name="random_discrete",
                        episode_index=ep,
                    )
                )
                records.append(
                    run_spin_and_fire_episode(game, ep, max_steps=args.max_steps)
                )
                if ppo_policy is not None:
                    records.append(
                        run_discrete_episode(
                            env,
                            ppo_policy,
                            agent_name="ppo",
                            episode_index=ep,
                        )
                    )
        finally:
            env.close()

    if args.gamescaling_runs is not None:
        records.extend(load_upstream_results(args.gamescaling_runs, args.gamescaling_label))

    table = summarize_table(records)
    print(table)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps([asdict(r) for r in records], indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

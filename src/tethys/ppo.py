"""CleanRL-style CNN + PPO trainer and checkpoint utilities for Tethys.

Decoupled from ``vizdoom`` at import time so unit tests run with only PyTorch
and NumPy. ``TethysDoomEnv`` is imported lazily inside ``main()``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.distributions.categorical import Categorical


@dataclass
class PPOConfig:
    """Hyperparameters tuned for single-GPU RTX 3050 (6 GB VRAM) training."""

    game: str = "defend_the_center"
    total_timesteps: int = 100_000
    rollout_steps: int = 128
    num_epochs: int = 4
    minibatch_size: int = 32
    learning_rate: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 42
    max_steps: int = 350


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve ``'auto'`` to CUDA when available, otherwise CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def layer_init(
    layer: nn.Linear | nn.Conv2d,
    std: float = math.sqrt(2.0),
    bias_const: float = 0.0,
) -> nn.Linear | nn.Conv2d:
    """Apply orthogonal weight initialization and constant bias (CleanRL style)."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCriticCNN(nn.Module):
    """Nature-DQN CNN backbone with separate linear actor and critic heads."""

    OBS_HEIGHT = 84
    OBS_WIDTH = 84

    def __init__(self, num_actions: int, in_channels: int = 4) -> None:
        super().__init__()
        if num_actions <= 0:
            raise ValueError(f"num_actions must be positive, got {num_actions}")
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        self.num_actions = int(num_actions)
        self.in_channels = int(in_channels)
        self.network = nn.Sequential(
            layer_init(nn.Conv2d(self.in_channels, 32, kernel_size=8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 512)),
            nn.ReLU(),
        )
        self.actor = layer_init(nn.Linear(512, self.num_actions), std=0.01)
        self.critic = layer_init(nn.Linear(512, 1), std=1.0)

    def _preprocess_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim != 4:
            raise ValueError(f"Expected 4D obs (N, C, H, W), got {tuple(obs.shape)}")
        expected_tail = (self.in_channels, self.OBS_HEIGHT, self.OBS_WIDTH)
        if tuple(obs.shape[1:]) != expected_tail:
            raise ValueError(
                f"Expected obs shape (N, {expected_tail[0]}, {expected_tail[1]}, "
                f"{expected_tail[2]}), got {tuple(obs.shape)}"
            )
        if obs.dtype == torch.uint8:
            return obs.to(torch.float32) / 255.0
        if obs.is_floating_point():
            return obs.to(torch.float32)
        raise TypeError(f"Unsupported observation dtype: {obs.dtype}")

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits, value)`` with shapes ``(N, num_actions)`` and ``(N,)``."""
        hidden = self.network(self._preprocess_obs(obs))
        return self.actor(hidden), self.critic(hidden).squeeze(-1)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Return state value estimate V(s) with shape ``(N,)``."""
        return self.critic(self.network(self._preprocess_obs(obs))).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or evaluate actions -> ``(action, log_prob, entropy, value)``."""
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    @torch.no_grad()
    def act_greedy(self, obs: torch.Tensor) -> torch.Tensor:
        """Return argmax action indices with shape ``(N,)`` for deterministic eval."""
        logits, _ = self.forward(obs)
        return torch.argmax(logits, dim=-1)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: float | torch.Tensor,
    next_done: float | torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE-lambda) and returns.

    CleanRL indexing: ``dones[t] = 1`` if ``obs[t]`` starts a new episode, and
    ``next_done = 1`` if the state after ``rewards[-1]`` is terminal.
        delta_t = r_t + gamma * V(s_{t+1}) * (1 - d_{t+1}) - V(s_t)
        A_t     = delta_t + gamma * lambda * (1 - d_{t+1}) * A_{t+1}
        R_t     = A_t + V(s_t)
    """
    if rewards.ndim != 1 or values.shape != rewards.shape or dones.shape != rewards.shape:
        raise ValueError(
            "rewards, values, and dones must be 1D with equal shape; got "
            f"{tuple(rewards.shape)}, {tuple(values.shape)}, {tuple(dones.shape)}"
        )

    num_steps = rewards.shape[0]
    rewards_f = rewards.to(torch.float32)
    values_f = values.to(torch.float32)
    dones_f = dones.to(torch.float32)
    advantages = torch.zeros(num_steps, dtype=torch.float32, device=rewards.device)
    next_val_t = torch.as_tensor(next_value, dtype=torch.float32, device=rewards.device).reshape(())
    next_done_t = torch.as_tensor(next_done, dtype=torch.float32, device=rewards.device).reshape(())

    last_gae_lam = torch.zeros((), dtype=torch.float32, device=rewards.device)
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_non_terminal = 1.0 - next_done_t
            next_val = next_val_t
        else:
            next_non_terminal = 1.0 - dones_f[t + 1]
            next_val = values_f[t + 1]
        delta = rewards_f[t] + gamma * next_val * next_non_terminal - values_f[t]
        last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
        advantages[t] = last_gae_lam

    return advantages, advantages + values_f


def ppo_update(
    model: ActorCriticCNN,
    optimizer: torch.optim.Optimizer,
    obs: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    returns: torch.Tensor,
    advantages: torch.Tensor,
    cfg: PPOConfig,
) -> dict[str, float]:
    """Run ``cfg.num_epochs`` of shuffled minibatch PPO updates."""
    batch_size = int(obs.shape[0])
    if batch_size <= 0:
        raise ValueError("Cannot run ppo_update on an empty batch")
    if cfg.num_epochs <= 0 or cfg.minibatch_size <= 0:
        raise ValueError("num_epochs and minibatch_size must be positive")
    for name, t in (
        ("actions", actions),
        ("old_log_probs", old_log_probs),
        ("returns", returns),
        ("advantages", advantages),
    ):
        if tuple(t.shape) != (batch_size,):
            raise ValueError(f"{name} must have shape ({batch_size},), got {tuple(t.shape)}")

    actions_l = actions.to(torch.long)
    old_lp_f = old_log_probs.to(torch.float32)
    returns_f = returns.to(torch.float32)
    adv_f = advantages.to(torch.float32)

    totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
    num_mb = 0
    for _ in range(cfg.num_epochs):
        perm = torch.randperm(batch_size, device=obs.device)
        for start in range(0, batch_size, cfg.minibatch_size):
            mb = perm[start : start + cfg.minibatch_size]
            _, new_lp, entropy, new_val = model.get_action_and_value(obs[mb], actions_l[mb])
            log_ratio = new_lp - old_lp_f[mb]
            ratio = log_ratio.exp()
            with torch.no_grad():
                # CleanRL k3 estimator: unbiased and non-negative.
                approx_kl = ((ratio - 1.0) - log_ratio).mean()

            mb_adv = adv_f[mb]
            if mb_adv.numel() > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)

            pg_loss = torch.max(
                -mb_adv * ratio,
                -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef),
            ).mean()
            v_loss = 0.5 * ((new_val - returns_f[mb]) ** 2).mean()
            ent_mean = entropy.mean()
            loss = pg_loss - cfg.ent_coef * ent_mean + cfg.vf_coef * v_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            totals["policy_loss"] += float(pg_loss.item())
            totals["value_loss"] += float(v_loss.item())
            totals["entropy"] += float(ent_mean.item())
            totals["approx_kl"] += float(approx_kl.item())
            num_mb += 1

    return {k: v / num_mb for k, v in totals.items()}


def save_checkpoint(
    path: str | Path,
    model: ActorCriticCNN,
    cfg: PPOConfig,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save weights, architecture dimensions, config, and run metadata."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "num_actions": int(model.num_actions),
        "in_channels": int(model.in_channels),
        "config": asdict(cfg),
        "metadata": dict(metadata) if metadata is not None else {},
    }
    tmp_path = ckpt_path.with_name(ckpt_path.name + ".tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return ckpt_path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[ActorCriticCNN, PPOConfig, dict[str, Any]]:
    """Safely load a checkpoint saved by :func:`save_checkpoint`."""
    ckpt_path = Path(path)
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected checkpoint dict at {ckpt_path}, got {type(payload).__name__}")
    missing = {"state_dict", "num_actions", "in_channels", "config"} - set(payload.keys())
    if missing:
        raise ValueError(f"Checkpoint at {ckpt_path} is missing keys: {sorted(missing)}")
    if not isinstance(payload["config"], dict):
        raise ValueError("Checkpoint config must be a dict")

    unknown = set(payload["config"]) - {f.name for f in fields(PPOConfig)}
    if unknown:
        raise ValueError(f"Checkpoint at {ckpt_path} has unknown config keys: {sorted(unknown)}")
    cfg = PPOConfig(**payload["config"])
    model = ActorCriticCNN(int(payload["num_actions"]), int(payload["in_channels"])).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, cfg, dict(payload.get("metadata") or {})


def train_ppo(
    env_factory: Callable[[], Any],
    cfg: PPOConfig,
    output_dir: str | Path,
    device: str = "auto",
) -> dict[str, Any]:
    """Train single-env PPO with exact time-limit truncation bootstrapping.

    On ``truncated=True`` and ``terminated=False``, bootstrap ``V(s_final)``
    into the buffered reward (``r'_t = r_t + gamma * V(s_final)``) and mark
    ``next_done = 1.0`` so GAE does not bleed into the next episode. Logged
    returns remain the raw, un-bootstrapped environment returns.
    """
    if cfg.rollout_steps <= 0 or cfg.total_timesteps < cfg.rollout_steps:
        raise ValueError("Require rollout_steps > 0 and total_timesteps >= rollout_steps")
    if cfg.num_epochs <= 0 or cfg.minibatch_size <= 0:
        raise ValueError("num_epochs and minibatch_size must be positive")

    torch_device = resolve_device(device)
    _set_seed(cfg.seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    best_path, final_path = out_path / "best_model.pt", out_path / "final_model.pt"
    log_path = out_path / "train_log.jsonl"

    env = env_factory()
    start_time = time.perf_counter()
    try:
        obs_np, _ = env.reset(seed=cfg.seed)
        h, w = ActorCriticCNN.OBS_HEIGHT, ActorCriticCNN.OBS_WIDTH
        if obs_np.ndim != 3 or obs_np.shape[1:] != (h, w):
            raise ValueError(f"Expected env obs shape (C, {h}, {w}), got {tuple(obs_np.shape)}")
        in_channels = int(obs_np.shape[0])
        obs_dtype = torch.uint8 if obs_np.dtype == np.uint8 else torch.float32

        model = ActorCriticCNN(env.num_actions, in_channels=in_channels).to(torch_device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)

        t_steps = cfg.rollout_steps
        obs_buf = torch.zeros((t_steps, in_channels, h, w), dtype=obs_dtype, device=torch_device)
        act_buf = torch.zeros(t_steps, dtype=torch.long, device=torch_device)
        lp_buf = torch.zeros(t_steps, dtype=torch.float32, device=torch_device)
        rew_buf = torch.zeros(t_steps, dtype=torch.float32, device=torch_device)
        done_buf = torch.zeros(t_steps, dtype=torch.float32, device=torch_device)
        val_buf = torch.zeros(t_steps, dtype=torch.float32, device=torch_device)

        num_updates = cfg.total_timesteps // t_steps
        next_obs_t = torch.as_tensor(obs_np, dtype=obs_dtype, device=torch_device)
        next_done, global_step, ep_return, ep_count = 0.0, 0, 0.0, 0
        completed_returns: list[float] = []
        best_score = float("-inf")
        last_metrics: dict[str, float] = {}

        with log_path.open("w", encoding="utf-8") as log_file:
            for update in range(1, num_updates + 1):
                current_lr = (1.0 - (update - 1.0) / num_updates) * cfg.learning_rate
                optimizer.param_groups[0]["lr"] = current_lr

                model.eval()
                with torch.no_grad():
                    for step in range(t_steps):
                        global_step += 1
                        obs_buf[step], done_buf[step] = next_obs_t, next_done
                        action, log_prob, _, value = model.get_action_and_value(next_obs_t.unsqueeze(0))
                        act_buf[step], lp_buf[step], val_buf[step] = action[0], log_prob[0], value[0]

                        next_obs_np, reward, terminated, truncated, _ = env.step(int(action.item()))
                        raw_reward = float(reward)
                        ep_return += raw_reward
                        done = bool(terminated or truncated)
                        next_obs_after = torch.as_tensor(next_obs_np, dtype=obs_dtype, device=torch_device)

                        if truncated and not terminated:
                            boot = float(model.get_value(next_obs_after.unsqueeze(0)).item())
                            rew_buf[step] = raw_reward + cfg.gamma * boot
                        else:
                            rew_buf[step] = raw_reward

                        next_done = 1.0 if done else 0.0
                        if done:
                            completed_returns.append(ep_return)
                            ep_count += 1
                            ep_return = 0.0
                            reset_obs_np, _ = env.reset(seed=cfg.seed + ep_count)
                            next_obs_t = torch.as_tensor(reset_obs_np, dtype=obs_dtype, device=torch_device)
                        else:
                            next_obs_t = next_obs_after
                    next_value = model.get_value(next_obs_t.unsqueeze(0))[0]

                advantages, returns = compute_gae(
                    rew_buf, val_buf, done_buf, next_value, next_done, cfg.gamma, cfg.gae_lambda
                )
                model.train()
                last_metrics = ppo_update(
                    model, optimizer, obs_buf, act_buf, lp_buf, returns, advantages, cfg
                )

                mean_r10 = float(np.mean(completed_returns[-10:])) if completed_returns else None
                if mean_r10 is not None and mean_r10 > best_score:
                    best_score = mean_r10
                    save_checkpoint(
                        best_path, model, cfg,
                        {"update": update, "global_step": global_step, "episodes": ep_count, "best_score": best_score},
                    )
                record = {
                    "update": update, "global_step": global_step, "learning_rate": current_lr,
                    "episodes": ep_count, "mean_return_10": mean_r10,
                    "last_return": completed_returns[-1] if completed_returns else None,
                    "elapsed_s": time.perf_counter() - start_time, **last_metrics,
                }
                log_file.write(json.dumps(record) + "\n")
                log_file.flush()

        final_meta = {
            "num_updates": num_updates, "global_step": global_step, "episodes": ep_count,
            "best_score": best_score if math.isfinite(best_score) else None,
        }
        save_checkpoint(final_path, model, cfg, metadata=final_meta)
        # No best from this run: overwrite whatever an earlier run left in output_dir.
        if not math.isfinite(best_score):
            save_checkpoint(best_path, model, cfg, metadata=final_meta)
        return {
            "final_checkpoint": str(final_path), "best_checkpoint": str(best_path),
            "log_path": str(log_path), "last_metrics": last_metrics, **final_meta,
        }
    finally:
        env.close()


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for PPO training."""
    defaults = PPOConfig()
    parser = argparse.ArgumentParser(description="Train a CleanRL-style CNN + PPO agent on ViZDoom.")
    parser.add_argument("--game", type=str, default=defaults.game)
    parser.add_argument("--total-timesteps", type=int, default=defaults.total_timesteps)
    parser.add_argument("--output-dir", type=str, default="runs/ppo_defend_the_center")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", type=str, default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point; imports ``TethysDoomEnv`` lazily to stay vizdoom-free."""
    args = build_arg_parser().parse_args(argv)
    from tethys.env_ppo import TethysDoomEnv

    cfg = PPOConfig(game=args.game, total_timesteps=args.total_timesteps, seed=args.seed)
    summary = train_ppo(
        env_factory=lambda: TethysDoomEnv(game=cfg.game, max_steps=cfg.max_steps),
        cfg=cfg,
        output_dir=args.output_dir,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

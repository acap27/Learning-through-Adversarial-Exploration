# PROVENANCE
#   Written by: Claude (Anthropic), AI-generated 2026-11-26 at the student's
#     request. This is NOT the student's own work. See README "Authorship
#     and AI use" and THIRD_PARTY_NOTICES.md.
#   "Adapted" below means written by Claude from its knowledge of the cited
#     source, not copied from that source's repository. Line-by-line
#     similarity to the source has not been checked.
#   Adapted:
#     - Agent (actor-critic network, orthogonal init), compute_gae, ppo_update:
#       closely follow CleanRL's ppo_continuous_action.py (Huang et al., 2022;
#       MIT License, Copyright (c) 2019 CleanRL developers).
#     - RunningMeanStd: standard parallel mean/variance algorithm (Chan et al.,
#       1979), in the form used by OpenAI Baselines and Gymnasium.
#     - RewardScaler: reimplements the idea of Gymnasium's NormalizeReward
#       wrapper (MIT License, Copyright (c) 2016 OpenAI, (c) 2022 Farama
#       Foundation).
#   Original to this project: splitting PPO into reusable pieces so that two
#     agents can share them; nothing algorithmically new.

"""Minimal PPO building blocks shared by the protagonist and the adversary.

The implementation follows CleanRL's single-file ``ppo_continuous_action.py``
(Huang et al., 2022): separate tanh MLPs for actor and critic, a
state-independent log-std, GAE, clipped surrogate loss, advantage
normalization, and gradient-norm clipping. It is split into small pieces here
so that ``train.py`` can run two PPO learners in one environment.

Contents:
    RunningMeanStd  running mean/variance, used for observation and reward
                    normalization and by the RND bonus.
    RewardScaler    divides rewards by the std of the discounted return, as
                    Gymnasium's NormalizeReward wrapper does. Each agent
                    has its own, because their rewards differ.
    Agent           Gaussian actor-critic network.
    compute_gae     generalized advantage estimation over a rollout.
    ppo_update      one PPO optimization phase on a rollout batch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.normal import Normal


class RunningMeanStd:
    """Running mean and variance with the parallel (Chan et al.) update."""

    def __init__(self, shape: tuple[int, ...] = (), epsilon: float = 1e-4):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        """Fold a batch ``x`` of shape (batch, *shape) into the statistics."""
        batch_mean, batch_var, batch_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m2 = self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / total
        self.mean, self.var, self.count = new_mean, m2 / total, total

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict) -> None:
        self.mean, self.var, self.count = state["mean"], state["var"], state["count"]


class RewardScaler:
    """Scale rewards by the running std of each env's discounted return.

    The reward is not mean-shifted, so its sign is kept. This matters for
    the adversary, whose reward is the negated protagonist reward.
    """

    def __init__(self, num_envs: int, gamma: float):
        self.gamma = gamma
        self.returns = np.zeros(num_envs, np.float64)
        self.rms = RunningMeanStd(())

    def __call__(self, rewards: np.ndarray, dones: np.ndarray) -> np.ndarray:
        self.returns = self.returns * self.gamma + rewards
        self.rms.update(self.returns)
        self.returns[dones] = 0.0
        return rewards / np.sqrt(self.rms.var + 1e-8)


def _layer(in_dim: int, out_dim: int, std: float = np.sqrt(2)) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class Agent(nn.Module):
    """Gaussian policy plus value function (separate 2x64 tanh MLPs).

    Actions are sampled unbounded; the environment wrapper clips them. The
    log-probability is that of the unclipped sample, as in CleanRL.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64):
        super().__init__()
        self.critic = nn.Sequential(
            _layer(obs_dim, hidden), nn.Tanh(),
            _layer(hidden, hidden), nn.Tanh(),
            _layer(hidden, 1, std=1.0),
        )
        self.actor_mean = nn.Sequential(
            _layer(obs_dim, hidden), nn.Tanh(),
            _layer(hidden, hidden), nn.Tanh(),
            _layer(hidden, act_dim, std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        """Sample (or score) an action. Returns (action, log_prob, entropy, value)."""
        mean = self.actor_mean(obs)
        std = self.actor_logstd.expand_as(mean).exp()
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.get_value(obs)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        """Mean action, used for evaluation."""
        return self.actor_mean(obs)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    next_done: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized advantage estimation over a (T, num_envs) rollout.

    ``dones[t]`` marks that ``obs[t]`` is the first observation of a new
    episode (CleanRL convention). Time-limit truncations are handled before
    this function: ``train.py`` adds ``gamma * V(final_obs)`` to the reward
    of the truncated step, so every done can be treated as terminal here.

    Returns:
        (advantages, returns), each shaped like ``rewards``.
    """
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(next_value)
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_nonterminal, next_values = 1.0 - next_done, next_value
        else:
            next_nonterminal, next_values = 1.0 - dones[t + 1], values[t + 1]
        delta = rewards[t] + gamma * next_values * next_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values


@dataclass
class PPOConfig:
    """PPO optimization hyperparameters (CleanRL MuJoCo defaults)."""

    update_epochs: int = 10
    num_minibatches: int = 32
    clip_coef: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None


def ppo_update(
    agent: Agent,
    optimizer: torch.optim.Optimizer,
    obs: torch.Tensor,
    actions: torch.Tensor,
    logprobs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    cfg: PPOConfig,
) -> dict[str, float]:
    """Run PPO epochs on one flattened rollout batch.

    All tensors must already be flattened to a leading batch dimension.

    Returns:
        Mean statistics from the last epoch (losses, approximate KL, clip fraction).
    """
    batch_size = obs.shape[0]
    minibatch_size = max(1, batch_size // cfg.num_minibatches)
    indices = np.arange(batch_size)
    stats: dict[str, list[float]] = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clipfrac": []}

    for _ in range(cfg.update_epochs):
        np.random.shuffle(indices)
        epoch_kls = []
        for start in range(0, batch_size, minibatch_size):
            mb = indices[start : start + minibatch_size]
            _, new_logprob, entropy, new_value = agent.get_action_and_value(obs[mb], actions[mb])
            log_ratio = new_logprob - logprobs[mb]
            ratio = log_ratio.exp()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean()
                clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()

            mb_adv = advantages[mb]
            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
            pg_loss = torch.max(
                -mb_adv * ratio,
                -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef),
            ).mean()
            v_loss = 0.5 * ((new_value - returns[mb]) ** 2).mean()
            ent = entropy.mean()
            loss = pg_loss - cfg.ent_coef * ent + cfg.vf_coef * v_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()

            stats["policy_loss"].append(pg_loss.item())
            stats["value_loss"].append(v_loss.item())
            stats["entropy"].append(ent.item())
            stats["approx_kl"].append(approx_kl.item())
            stats["clipfrac"].append(clipfrac.item())
            epoch_kls.append(approx_kl.item())
        if cfg.target_kl is not None and np.mean(epoch_kls) > cfg.target_kl:
            break

    return {k: float(np.mean(v)) for k, v in stats.items()}

# PROVENANCE
#   Written by: Claude (Anthropic), AI-generated 2026-11-26 at the student's
#     request. This is NOT the student's own work. See README "Authorship
#     and AI use" and THIRD_PARTY_NOTICES.md.
#   "Adapted" below means written by Claude from its knowledge of the cited
#     source, not copied from that source's repository. Line-by-line
#     similarity to the source has not been checked.
#   Adapted: the RND algorithm is from Burda et al. (2019), "Exploration by
#     Random Network Distillation". The code is Claude's own and does not come
#     from the authors' repository.
#   Original to this project: the simplifications listed in the RNDBonus
#     docstring, and the bonus interface (compute/update/state_dict) used to
#     plug bonuses into the adversary's reward. The research idea of rewarding
#     the ADVERSARY with an exploration bonus is the student's.

"""Exploration bonuses for the adversary's reward.

This is the experimental variable of the project. In standard RARL the
adversary's reward is ``-r_protagonist``. Here it can be

    r_adversary = -r_protagonist + beta * bonus(s_next)

where ``bonus`` measures how novel the state the adversary pushed the robot
into is. The hypothesis: an adversary paid to drive the protagonist into
unfamiliar states exposes it to more diverse situations, giving a more robust
policy.

Each bonus provides:
    compute(next_obs) -> np.ndarray   per-transition bonus, roughly unit scale
    update(next_obs)  -> dict         learn from a rollout's next observations
    state_dict()                      for checkpointing

Add a new bonus by writing a class with that interface and registering it in
``BONUSES``. ``train.py --bonus <name>`` will then use it.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from rarl.ppo import RunningMeanStd


class RNDBonus:
    """Random Network Distillation (Burda et al., 2019).

    A fixed, randomly initialized *target* network maps each state to an
    embedding. A *predictor* network is trained to match it on visited
    states. The prediction error is large for rarely seen states, so it acts
    as a novelty bonus.

    Simplifications compared with the original paper, to fit this project:
      * The bonus is added to the adversary's extrinsic reward and learned by
        one critic, instead of a separate non-episodic intrinsic value head.
      * Normalization: the raw prediction error is divided by an exponential
        moving average (EMA) of recent raw errors (about the last 100 env
        steps x num_envs). The bonus therefore averages about 1, so ``beta``
        is "bonus per unit of per-step task reward". A value > 1 means the
        state is more novel than recently visited states. The original paper
        instead divides by a running std of intrinsic *returns*.
        History: the first version divided by an all-time running std of raw
        errors. That std stayed dominated by the huge errors from the first
        rollouts, which shrank the bonus to about 0.02 for most of training
        (bug found 2026-11-26 after the first baseline; those runs are archived
        in runs_archive/).
      * Inputs are whitened with their own running statistics and clipped to
        [-5, 5], as in the paper.
    """

    def __init__(self, obs_dim: int, embed_dim: int = 64, hidden: int = 128, lr: float = 1e-4,
                 update_epochs: int = 4, minibatch_size: int = 256, scale_decay: float = 0.99):
        def mlp():
            return nn.Sequential(
                nn.Linear(obs_dim, hidden), nn.LeakyReLU(),
                nn.Linear(hidden, hidden), nn.LeakyReLU(),
                nn.Linear(hidden, embed_dim),
            )

        self.target = mlp()
        self.predictor = mlp()
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=lr)
        self.obs_rms = RunningMeanStd((obs_dim,))
        # EMA of the mean raw prediction error; set on the first compute() call.
        self.scale_decay = scale_decay
        self.bonus_scale: float | None = None
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size

    def _prep(self, obs: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(self.obs_rms.normalize(obs, clip=5.0), dtype=torch.float32)

    @torch.no_grad()
    def compute(self, next_obs: np.ndarray) -> np.ndarray:
        """Novelty bonus for a batch of raw next-observations (averages about 1)."""
        x = self._prep(next_obs)
        raw = ((self.predictor(x) - self.target(x)) ** 2).mean(-1).numpy().astype(np.float64)
        batch_mean = float(raw.mean())
        if self.bonus_scale is None:
            self.bonus_scale = batch_mean
        else:
            self.bonus_scale = self.scale_decay * self.bonus_scale + (1 - self.scale_decay) * batch_mean
        return raw / (self.bonus_scale + 1e-8)

    def update(self, next_obs: np.ndarray) -> dict[str, float]:
        """Train the predictor on a rollout's next observations (batch, obs_dim)."""
        self.obs_rms.update(next_obs)
        x = self._prep(next_obs)
        losses = []
        for _ in range(self.update_epochs):
            perm = torch.randperm(x.shape[0])
            for start in range(0, x.shape[0], self.minibatch_size):
                mb = x[perm[start : start + self.minibatch_size]]
                loss = ((self.predictor(mb) - self.target(mb)) ** 2).mean()
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                losses.append(loss.item())
        return {"rnd_loss": float(np.mean(losses))}

    def state_dict(self) -> dict:
        return {
            "target": self.target.state_dict(),
            "predictor": self.predictor.state_dict(),
            "obs_rms": self.obs_rms.state_dict(),
            "bonus_scale": self.bonus_scale,
        }


BONUSES = {"rnd": RNDBonus}


def make_bonus(name: str, obs_dim: int):
    """Return a bonus object for ``name``, or None for ``"none"``."""
    if name == "none":
        return None
    if name not in BONUSES:
        raise ValueError(f"Unknown bonus '{name}'. Known: none, {', '.join(BONUSES)}")
    return BONUSES[name](obs_dim)

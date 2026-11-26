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
      * The bonus is divided by a running std of raw bonuses (not of intrinsic
        returns), so ``beta`` is roughly "bonus units per unit of per-step
        task reward".
      * Inputs are whitened with their own running statistics and clipped to
        [-5, 5], as in the paper.
    """

    def __init__(self, obs_dim: int, embed_dim: int = 64, hidden: int = 128, lr: float = 1e-4,
                 update_epochs: int = 4, minibatch_size: int = 256):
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
        self.bonus_rms = RunningMeanStd(())
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size

    def _prep(self, obs: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(self.obs_rms.normalize(obs, clip=5.0), dtype=torch.float32)

    @torch.no_grad()
    def compute(self, next_obs: np.ndarray) -> np.ndarray:
        """Normalized novelty bonus for a batch of raw next-observations."""
        x = self._prep(next_obs)
        raw = ((self.predictor(x) - self.target(x)) ** 2).mean(-1).numpy().astype(np.float64)
        self.bonus_rms.update(raw)
        return raw / np.sqrt(self.bonus_rms.var + 1e-8)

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
            "bonus_rms": self.bonus_rms.state_dict(),
        }


BONUSES = {"rnd": RNDBonus}


def make_bonus(name: str, obs_dim: int):
    """Return a bonus object for ``name``, or None for ``"none"``."""
    if name == "none":
        return None
    if name not in BONUSES:
        raise ValueError(f"Unknown bonus '{name}'. Known: none, {', '.join(BONUSES)}")
    return BONUSES[name](obs_dim)

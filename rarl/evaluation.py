# PROVENANCE
#   Written by: Claude (Anthropic), AI-generated 2026-11-26 at the student's
#     request. This is NOT the student's own work. See README "Authorship
#     and AI use" and THIRD_PARTY_NOTICES.md.
#   "Adapted" below means written by Claude from its knowledge of the cited
#     source, not copied from that source's repository. Line-by-line
#     similarity to the source has not been checked.
#   Adapted: none beyond a standard RL evaluation loop.
#   Original to this project: Claude-written boilerplate.

"""Evaluation helpers shared by ``train.py`` (periodic checks) and ``evaluate.py``.

Evaluation always uses the protagonist's *deterministic* (mean) action and
observation-normalization statistics frozen at their trained values. The
adversary is disabled unless an adversary agent is passed explicitly.
"""

from __future__ import annotations

import numpy as np
import torch

from rarl.ppo import Agent, RunningMeanStd


def run_episodes(
    env,
    protagonist: Agent,
    obs_rms: RunningMeanStd,
    num_episodes: int,
    seed: int,
    adversary: Agent | None = None,
) -> np.ndarray:
    """Return the undiscounted task return of each of ``num_episodes`` episodes.

    Args:
        env: An ``AdversarialWrapper`` env. Its dynamics (mass/friction) are
            used as they are, so call ``set_dynamics`` first if needed.
        protagonist: Policy under test.
        obs_rms: Observation statistics from training (not updated here).
        num_episodes: Number of episodes; episode ``i`` is reset with ``seed + i``.
        adversary: If given, its deterministic forces are applied, e.g. to
            measure performance against the trained adversary.
    """
    returns = np.zeros(num_episodes)
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            x = torch.as_tensor(obs_rms.normalize(obs[None]), dtype=torch.float32)
            pro_action = protagonist.act_deterministic(x)[0].numpy()
            if adversary is not None:
                adv_action = adversary.act_deterministic(x)[0].numpy()
            else:
                adv_action = np.zeros(env.adv_dim)
            obs, reward, terminated, truncated, _ = env.step(np.concatenate([pro_action, adv_action]))
            total += reward
            done = terminated or truncated
        returns[ep] = total
    return returns

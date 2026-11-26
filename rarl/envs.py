# PROVENANCE
#   Written by: Claude (Anthropic), AI-generated 2026-11-26 at the student's
#     request. This is NOT the student's own work. See README "Authorship
#     and AI use" and THIRD_PARTY_NOTICES.md.
#   "Adapted" below means written by Claude from its knowledge of the cited
#     source, not copied from that source's repository. Line-by-line
#     similarity to the source has not been checked.
#   Adapted: the adversary design (which bodies are pushed, 2D forces) and the
#     mass/friction evaluation follow Pinto et al. (2017), "Robust Adversarial
#     Reinforcement Learning". The code is Claude's own and does not come from
#     the rllab-adv / gym-adv repositories.
#   Original to this project: the implementation on Gymnasium 1.0 / MuJoCo via
#     xfrc_applied, and the force magnitudes (Claude's calibration; see README).

"""Adversarial MuJoCo environments for RARL.

This module turns a standard Gymnasium MuJoCo task into a two-player game, in
the style of Pinto et al., "Robust Adversarial Reinforcement Learning" (ICML
2017):

* The **protagonist** controls the robot's normal joint torques.
* The **adversary** applies external 2D forces (x and z, in the robot's plane
  of motion) to one or more chosen bodies, e.g. Hopper's foot.

To keep the training loop simple, the wrapped environment takes ONE flat
action vector ``[protagonist_action, adversary_action]`` and splits it
internally. ``AdversarialWrapper.pro_dim`` and ``.adv_dim`` give the sizes.

It also provides :func:`set_dynamics`, which rescales body mass and ground
friction. RARL's robustness evaluation trains under nominal dynamics, then
tests the protagonist (with no adversary) over a grid of these scales.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np


@dataclass(frozen=True)
class EnvConfig:
    """Per-task settings for the adversary and for robustness evaluation.

    Attributes:
        adv_bodies: MuJoCo body names the adversary pushes on. Each body gets a
            2D (x, z) force, so the adversary's action has 2 * len(adv_bodies)
            dimensions.
        adv_max_force: Force (newtons) applied when an adversary action
            component is at +/-1. This is the main knob for adversary
            strength. The values below were chosen for this reimplementation
            and are NOT taken from the RARL paper. Only Hopper's was
            calibrated; the others are untested guesses.
        mass_bodies: Bodies whose mass is scaled by ``set_dynamics`` during
            evaluation (RARL varied the torso mass for the locomotion tasks
            and the pole mass for the pendulum).
    """

    adv_bodies: tuple[str, ...]
    adv_max_force: float
    mass_bodies: tuple[str, ...]


# Adversary placement follows the RARL paper: pendulum pole, Hopper foot,
# HalfCheetah torso + both feet, Walker2d both feet.
ENV_CONFIGS: dict[str, EnvConfig] = {
    "InvertedPendulum-v5": EnvConfig(("pole",), 1.0, ("pole",)),
    # Hopper force: calibrated on 2M-step runs (README "Calibration notes").
    "Hopper-v5": EnvConfig(("foot",), 5.0, ("torso",)),
    "HalfCheetah-v5": EnvConfig(("torso", "bfoot", "ffoot"), 2.0, ("torso",)),
    "Walker2d-v5": EnvConfig(("foot", "foot_left"), 2.0, ("torso",)),
}


class AdversarialWrapper(gym.Wrapper):
    """Adds an adversary that applies external forces to selected bodies.

    The combined action space is the protagonist's original action space
    concatenated with the adversary's ``[-1, 1]^(2k)`` box. Adversary actions
    are clipped to [-1, 1] and multiplied by ``max_force``. The force is held
    for every physics substep of one environment step (MuJoCo's
    ``xfrc_applied``), then cleared so it never leaks into the next step or
    into a reset.

    With ``adversary_enabled=False`` the adversary half of the action is
    ignored. This gives the plain-PPO baseline and the clean evaluation
    setting while keeping one action layout everywhere.
    """

    def __init__(
        self,
        env: gym.Env,
        adv_bodies: tuple[str, ...],
        max_force: float,
        adversary_enabled: bool = True,
    ):
        super().__init__(env)
        model = env.unwrapped.model
        self._data = env.unwrapped.data
        self.adv_body_ids = []
        for name in adv_bodies:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id < 0:
                raise ValueError(f"Body '{name}' not found in {env.spec.id}")
            self.adv_body_ids.append(body_id)
        self.max_force = float(max_force)
        self.adversary_enabled = adversary_enabled

        pro_space = env.action_space
        self.pro_action_space = pro_space
        self.adv_action_space = gym.spaces.Box(-1.0, 1.0, (2 * len(adv_bodies),), np.float32)
        self.pro_dim = int(pro_space.shape[0])
        self.adv_dim = int(self.adv_action_space.shape[0])
        self.action_space = gym.spaces.Box(
            low=np.concatenate([pro_space.low, self.adv_action_space.low]).astype(np.float32),
            high=np.concatenate([pro_space.high, self.adv_action_space.high]).astype(np.float32),
            dtype=np.float32,
        )

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        pro_action = np.clip(action[: self.pro_dim], self.pro_action_space.low, self.pro_action_space.high)
        adv_action = np.clip(action[self.pro_dim :], -1.0, 1.0)

        self._data.xfrc_applied[:] = 0.0
        if self.adversary_enabled:
            for i, body_id in enumerate(self.adv_body_ids):
                # xfrc_applied rows are [fx, fy, fz, tx, ty, tz] in world frame.
                # These tasks move in the x-z plane, so only x and z are used.
                self._data.xfrc_applied[body_id, 0] = adv_action[2 * i] * self.max_force
                self._data.xfrc_applied[body_id, 2] = adv_action[2 * i + 1] * self.max_force

        obs, reward, terminated, truncated, info = self.env.step(pro_action)
        self._data.xfrc_applied[:] = 0.0
        return obs, reward, terminated, truncated, info


def make_env(env_id: str, adversary_enabled: bool = True, max_force: float | None = None) -> AdversarialWrapper:
    """Build ``env_id`` wrapped with its adversary.

    Args:
        env_id: One of the keys of ``ENV_CONFIGS``.
        adversary_enabled: If False, the adversary's actions have no effect.
        max_force: Overrides the default ``adv_max_force`` from ``ENV_CONFIGS``.
    """
    if env_id not in ENV_CONFIGS:
        raise ValueError(f"No adversary config for {env_id}. Known: {sorted(ENV_CONFIGS)}")
    cfg = ENV_CONFIGS[env_id]
    force = cfg.adv_max_force if max_force is None else max_force
    return AdversarialWrapper(gym.make(env_id), cfg.adv_bodies, force, adversary_enabled)


def set_dynamics(env: gym.Env, env_id: str, mass_scale: float = 1.0, friction_scale: float = 1.0) -> None:
    """Rescale mass and friction relative to the task's ORIGINAL values.

    The first call saves the nominal parameters on the env, so repeated calls
    never compound. ``mass_scale`` multiplies the mass (and, to keep density
    consistent, the rotational inertia) of ``ENV_CONFIGS[env_id].mass_bodies``.
    ``friction_scale`` multiplies the sliding-friction coefficient of every
    geom, which includes the floor and the feet.
    """
    model = env.unwrapped.model
    base = env.unwrapped
    if not hasattr(base, "_rarl_nominal"):
        base._rarl_nominal = (
            model.body_mass.copy(),
            model.body_inertia.copy(),
            model.geom_friction.copy(),
        )
    mass0, inertia0, friction0 = base._rarl_nominal

    model.body_mass[:] = mass0
    model.body_inertia[:] = inertia0
    model.geom_friction[:] = friction0
    for name in ENV_CONFIGS[env_id].mass_bodies:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        model.body_mass[body_id] = mass0[body_id] * mass_scale
        model.body_inertia[body_id] = inertia0[body_id] * mass_scale
    model.geom_friction[:, 0] = friction0[:, 0] * friction_scale

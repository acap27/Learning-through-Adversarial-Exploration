# PROVENANCE
#   Written by: Claude (Anthropic), AI-generated 2026-11-26 at the student's
#     request. This is NOT the student's own work. See README "Authorship
#     and AI use" and THIRD_PARTY_NOTICES.md.
#   "Adapted" below means written by Claude from its knowledge of the cited
#     source, not copied from that source's repository. Line-by-line
#     similarity to the source has not been checked.
#   Adapted:
#     - The rollout loop structure, observation/reward normalization, and the
#       time-limit bootstrap follow CleanRL's ppo_continuous_action.py
#       (MIT License, Copyright (c) 2019 CleanRL developers) and common PPO
#       practice.
#     - Alternating protagonist/adversary updates: RARL Algorithm 1
#       (Pinto et al., 2017).
#   Original to this project: running two PPO learners in one environment, and
#     the adversary reward -r + beta * bonus(s'). The idea of that reward is
#     the student's research question; the code is Claude's.

"""Train PPO, RARL, or RARL with an exploration bonus on the adversary.

Three experimental conditions, all run by this one script:

    PPO baseline     python train.py --env Hopper-v5 --no-adversary
    RARL             python train.py --env Hopper-v5
    RARL + RND       python train.py --env Hopper-v5 --bonus rnd --beta 0.5

How training works (RARL, Pinto et al. 2017, Algorithm 1):
    Each iteration collects one rollout of ``num_envs * num_steps``
    transitions in which both agents act at the same time. With
    ``--schedule alternate`` (the default, as in the paper) rollouts take
    turns: one updates only the protagonist, the next updates only the
    adversary, with the other agent frozen. With ``--schedule simultaneous``
    both agents are updated on every rollout. This uses the same data twice
    and is more sample-efficient, but departs from the paper.

Rewards:
    protagonist: r            (the environment's task reward)
    adversary:   -r + beta * bonus(s')   (beta = 0 or --bonus none gives zero-sum RARL)

Outputs, in ``<out-dir>/<env>/<condition>/seed<k>/``:
    config.json     every argument, for reproducibility
    progress.csv    one row per rollout (see ``LOG_COLUMNS`` below)
    checkpoint.pt   final networks + observation statistics, used by evaluate.py

``env_steps`` counts environment transitions. The PPO baseline and RARL see
the same number of transitions for the same ``--total-steps``, but with
``--schedule alternate`` the RARL protagonist gets only half the gradient
updates. Keep this in mind when comparing learning curves.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from rarl.envs import ENV_CONFIGS, make_env
from rarl.evaluation import run_episodes
from rarl.exploration import make_bonus
from rarl.ppo import Agent, PPOConfig, RewardScaler, RunningMeanStd, compute_gae, ppo_update

LOG_COLUMNS = [
    "rollout",         # rollout index, starting at 1
    "env_steps",       # total environment transitions so far
    "phase",           # which agent(s) were updated: pro, adv, both
    "train_return",    # mean task return of episodes finished this rollout (adversary active); blank if none finished
    "train_length",    # mean length of those episodes
    "eval_return",     # mean return over --eval-episodes clean episodes (no adversary, deterministic); blank between evals
    "bonus_mean",      # mean normalized exploration bonus this rollout (0 if no bonus)
    "adv_force_mean",  # mean |adversary action| in [0, 1]; how hard the adversary pushes
    "pro_policy_loss", "pro_value_loss", "pro_approx_kl",
    "adv_policy_loss", "adv_value_loss", "adv_approx_kl",
    "rnd_loss",
    "sps",             # environment steps per second (wall clock)
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("experiment")
    g.add_argument("--env", default="Hopper-v5", choices=sorted(ENV_CONFIGS))
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--total-steps", type=int, default=1_000_000, help="environment transitions to collect")
    g.add_argument("--no-adversary", action="store_true", help="plain PPO baseline (adversary disabled)")
    g.add_argument("--adv-max-force", type=float, default=None, help="override ENV_CONFIGS force scale (newtons)")
    g.add_argument("--schedule", choices=["alternate", "simultaneous"], default="alternate")
    g.add_argument("--bonus", default="none", help="adversary exploration bonus: none | rnd")
    g.add_argument("--beta", type=float, default=0.0, help="weight of the exploration bonus in the adversary reward")
    g.add_argument("--condition", default=None, help="name for this condition (default: derived from flags)")
    g.add_argument("--out-dir", default="runs")

    g = p.add_argument_group("PPO")
    g.add_argument("--num-envs", type=int, default=8)
    g.add_argument("--num-steps", type=int, default=256, help="steps per env per rollout")
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--anneal-lr", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--gamma", type=float, default=0.99)
    g.add_argument("--gae-lambda", type=float, default=0.95)
    g.add_argument("--update-epochs", type=int, default=10)
    g.add_argument("--num-minibatches", type=int, default=32)
    g.add_argument("--clip-coef", type=float, default=0.2)
    g.add_argument("--ent-coef", type=float, default=0.0)

    g = p.add_argument_group("logging")
    g.add_argument("--eval-every", type=int, default=10, help="clean evaluation every N rollouts")
    g.add_argument("--eval-episodes", type=int, default=5)
    args = p.parse_args()

    if args.no_adversary and (args.bonus != "none" or args.beta != 0):
        p.error("--bonus/--beta only apply to the adversary; drop them with --no-adversary")
    if args.bonus != "none" and args.beta == 0:
        p.error(f"--bonus {args.bonus} needs a nonzero --beta")
    if args.condition is None:
        if args.no_adversary:
            args.condition = "ppo"
        elif args.bonus == "none":
            args.condition = "rarl"
        else:
            args.condition = f"rarl_{args.bonus}_b{args.beta:g}"
    return args


def main() -> None:
    args = parse_args()
    run_dir = Path(args.out_dir) / args.env / args.condition / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # One thread per run: several runs are meant to share the machine in parallel.
    torch.set_num_threads(1)

    adversarial = not args.no_adversary
    envs = [make_env(args.env, adversarial, args.adv_max_force) for _ in range(args.num_envs)]
    eval_env = make_env(args.env, adversary_enabled=False)
    pro_dim, adv_dim = envs[0].pro_dim, envs[0].adv_dim
    obs_dim = envs[0].observation_space.shape[0]
    n, T = args.num_envs, args.num_steps

    protagonist = Agent(obs_dim, pro_dim)
    adversary = Agent(obs_dim, adv_dim)
    pro_opt = torch.optim.Adam(protagonist.parameters(), lr=args.lr, eps=1e-5)
    adv_opt = torch.optim.Adam(adversary.parameters(), lr=args.lr, eps=1e-5)
    ppo_cfg = PPOConfig(args.update_epochs, args.num_minibatches, args.clip_coef, args.ent_coef)
    bonus = make_bonus(args.bonus, obs_dim) if adversarial else None

    obs_rms = RunningMeanStd((obs_dim,))
    pro_scaler = RewardScaler(n, args.gamma)
    adv_scaler = RewardScaler(n, args.gamma)

    # Rollout storage, shape (T, num_envs, ...). Observations are stored normalized.
    b_obs = torch.zeros(T, n, obs_dim)
    b_dones = torch.zeros(T, n)
    b_pro_act, b_adv_act = torch.zeros(T, n, pro_dim), torch.zeros(T, n, adv_dim)
    b_pro_logp, b_adv_logp = torch.zeros(T, n), torch.zeros(T, n)
    b_pro_val, b_adv_val = torch.zeros(T, n), torch.zeros(T, n)
    b_pro_rew, b_adv_rew = torch.zeros(T, n), torch.zeros(T, n)
    raw_next_obs = np.zeros((T, n, obs_dim))  # true s' of every transition, for training the bonus

    raw_obs = np.stack([env.reset(seed=args.seed * 1000 + i)[0] for i, env in enumerate(envs)])
    done = np.zeros(n, dtype=bool)
    ep_return, ep_length = np.zeros(n), np.zeros(n, dtype=int)

    num_rollouts = args.total_steps // (n * T)
    env_steps = 0
    start = time.time()
    log_file = open(run_dir / "progress.csv", "w", newline="")
    logger = csv.DictWriter(log_file, fieldnames=LOG_COLUMNS)
    logger.writeheader()
    print(f"[{args.condition} seed {args.seed}] {num_rollouts} rollouts of {n * T} steps -> {run_dir}")

    for rollout in range(1, num_rollouts + 1):
        if not adversarial:
            phase = "pro"
        elif args.schedule == "simultaneous":
            phase = "both"
        else:
            phase = "pro" if rollout % 2 == 1 else "adv"
        if args.anneal_lr:
            lr = args.lr * (1.0 - (rollout - 1) / num_rollouts)
            for opt in (pro_opt, adv_opt):
                opt.param_groups[0]["lr"] = lr

        finished_returns, finished_lengths, bonuses, forces = [], [], [], []

        # ---- Collect a rollout with both agents acting ----
        for t in range(T):
            obs_rms.update(raw_obs)
            obs_t = torch.as_tensor(obs_rms.normalize(raw_obs), dtype=torch.float32)
            b_obs[t], b_dones[t] = obs_t, torch.as_tensor(done, dtype=torch.float32)

            with torch.no_grad():
                pro_a, pro_lp, _, pro_v = protagonist.get_action_and_value(obs_t)
                adv_a, adv_lp, _, adv_v = adversary.get_action_and_value(obs_t)
            if not adversarial:
                adv_a = torch.zeros_like(adv_a)
            b_pro_act[t], b_pro_logp[t], b_pro_val[t] = pro_a, pro_lp, pro_v
            b_adv_act[t], b_adv_logp[t], b_adv_val[t] = adv_a, adv_lp, adv_v
            forces.append(adv_a.clamp(-1, 1).abs().mean().item())

            actions = torch.cat([pro_a, adv_a], dim=1).numpy()
            next_obs = np.zeros_like(raw_obs)
            final_obs = np.zeros_like(raw_obs)  # true s' (before any auto-reset)
            rewards = np.zeros(n)
            terminated, truncated = np.zeros(n, bool), np.zeros(n, bool)
            for i, env in enumerate(envs):
                o, r, term, trunc, _ = env.step(actions[i])
                final_obs[i], rewards[i], terminated[i], truncated[i] = o, r, term, trunc
                ep_return[i] += r
                ep_length[i] += 1
                if term or trunc:
                    finished_returns.append(ep_return[i])
                    finished_lengths.append(ep_length[i])
                    ep_return[i], ep_length[i] = 0.0, 0
                    o, _ = env.reset()
                next_obs[i] = o
            done = terminated | truncated
            raw_next_obs[t] = final_obs

            # Rewards: protagonist gets r; adversary gets -r (+ beta * novelty of s').
            adv_rewards = -rewards
            if bonus is not None:
                b = bonus.compute(final_obs)
                bonuses.append(b.mean())
                adv_rewards = adv_rewards + args.beta * b
            pro_r = pro_scaler(rewards, done)
            adv_r = adv_scaler(adv_rewards, done)

            # Time-limit truncation is not a real terminal state: bootstrap
            # with V(s') so GAE can treat every done as terminal.
            trunc_only = truncated & ~terminated
            if trunc_only.any():
                fo = torch.as_tensor(obs_rms.normalize(final_obs[trunc_only]), dtype=torch.float32)
                with torch.no_grad():
                    pro_r[trunc_only] += args.gamma * protagonist.get_value(fo).numpy()
                    adv_r[trunc_only] += args.gamma * adversary.get_value(fo).numpy()
            b_pro_rew[t] = torch.as_tensor(pro_r, dtype=torch.float32)
            b_adv_rew[t] = torch.as_tensor(adv_r, dtype=torch.float32)

            raw_obs = next_obs
            env_steps += n

        # ---- Update the agent(s) for this phase ----
        next_obs_t = torch.as_tensor(obs_rms.normalize(raw_obs), dtype=torch.float32)
        next_done_t = torch.as_tensor(done, dtype=torch.float32)
        row = {k: "" for k in LOG_COLUMNS}

        def update(agent, opt, acts, logps, vals, rews, prefix):
            with torch.no_grad():
                next_v = agent.get_value(next_obs_t)
            adv, ret = compute_gae(rews, vals, b_dones, next_v, next_done_t, args.gamma, args.gae_lambda)
            stats = ppo_update(
                agent, opt, b_obs.reshape(-1, obs_dim), acts.reshape(-1, acts.shape[-1]),
                logps.reshape(-1), adv.reshape(-1), ret.reshape(-1), ppo_cfg,
            )
            for key in ("policy_loss", "value_loss", "approx_kl"):
                row[f"{prefix}_{key}"] = round(stats[key], 5)

        if phase in ("pro", "both"):
            update(protagonist, pro_opt, b_pro_act, b_pro_logp, b_pro_val, b_pro_rew, "pro")
        if phase in ("adv", "both"):
            update(adversary, adv_opt, b_adv_act, b_adv_logp, b_adv_val, b_adv_rew, "adv")
        if bonus is not None:
            row["rnd_loss"] = round(bonus.update(raw_next_obs.reshape(-1, obs_dim))["rnd_loss"], 6)

        # ---- Log ----
        row.update(
            rollout=rollout,
            env_steps=env_steps,
            phase=phase,
            bonus_mean=round(float(np.mean(bonuses)), 4) if bonuses else 0.0,
            adv_force_mean=round(float(np.mean(forces)), 4),
            sps=int(env_steps / (time.time() - start)),
        )
        if finished_returns:
            row["train_return"] = round(float(np.mean(finished_returns)), 2)
            row["train_length"] = round(float(np.mean(finished_lengths)), 1)
        if rollout % args.eval_every == 0 or rollout == num_rollouts:
            eval_returns = run_episodes(eval_env, protagonist, obs_rms, args.eval_episodes, seed=10_000 + rollout)
            row["eval_return"] = round(float(eval_returns.mean()), 2)
            print(f"  rollout {rollout:4d}/{num_rollouts}  steps {env_steps:8d}  "
                  f"eval {row['eval_return']:8.1f}  train {row['train_return']!s:>8}  sps {row['sps']}")
        logger.writerow(row)
        log_file.flush()

    log_file.close()
    torch.save(
        {
            "config": vars(args),
            "protagonist": protagonist.state_dict(),
            "adversary": adversary.state_dict(),
            "obs_rms": obs_rms.state_dict(),
            "obs_dim": obs_dim, "pro_dim": pro_dim, "adv_dim": adv_dim,
            "bonus": bonus.state_dict() if bonus is not None else None,
        },
        run_dir / "checkpoint.pt",
    )
    print(f"[{args.condition} seed {args.seed}] done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()

# PROVENANCE
#   Written by: Claude (Anthropic), AI-generated 2026-11-26 at the student's
#     request. This is NOT the student's own work. See README "Authorship
#     and AI use" and THIRD_PARTY_NOTICES.md.
#   "Adapted" below means written by Claude from its knowledge of the cited
#     source, not copied from that source's repository. Line-by-line
#     similarity to the source has not been checked.
#   Adapted: the evaluation protocol (train on nominal dynamics, test on a
#     mass x friction grid, no adversary) is from Pinto et al. (2017).
#   Original to this project: Claude-written boilerplate.

"""Robustness evaluation: test trained protagonists over a mass x friction grid.

This follows RARL's main robustness experiment: policies are trained under
nominal dynamics, then tested with NO adversary on environments whose mass
(``ENV_CONFIGS[env].mass_bodies``, e.g. Hopper's torso) and ground friction
are scaled.

Usage:
    python evaluate.py runs/Hopper-v5                  # every run under this folder
    python evaluate.py runs/Hopper-v5/rarl/seed0       # one run
    python evaluate.py runs/Hopper-v5 --mass-scales 0.5 1 1.5 --episodes 5 --workers 8

For each run directory that contains ``checkpoint.pt``, this writes
``eval_grid.csv`` with one row per (mass_scale, friction_scale) cell:
    mass_scale, friction_scale, mean_return, std_return, episodes

Each cell resets the same episode seeds, so every policy sees the same
initial states. Runs that already have ``eval_grid.csv`` are skipped unless
``--overwrite`` is given.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from rarl.envs import make_env, set_dynamics
from rarl.evaluation import run_episodes
from rarl.ppo import Agent, RunningMeanStd

DEFAULT_SCALES = [0.5, 0.75, 1.0, 1.25, 1.5]


def evaluate_run(run_dir: Path, mass_scales, friction_scales, episodes: int, seed: int) -> Path:
    """Evaluate one run over the grid and write ``eval_grid.csv``; returns its path."""
    torch.set_num_threads(1)
    ckpt = torch.load(run_dir / "checkpoint.pt", weights_only=False)
    env_id = ckpt["config"]["env"]
    protagonist = Agent(ckpt["obs_dim"], ckpt["pro_dim"])
    protagonist.load_state_dict(ckpt["protagonist"])
    obs_rms = RunningMeanStd((ckpt["obs_dim"],))
    obs_rms.load_state_dict(ckpt["obs_rms"])

    env = make_env(env_id, adversary_enabled=False)
    out_path = run_dir / "eval_grid.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mass_scale", "friction_scale", "mean_return", "std_return", "episodes"])
        for m in mass_scales:
            for fr in friction_scales:
                set_dynamics(env, env_id, mass_scale=m, friction_scale=fr)
                returns = run_episodes(env, protagonist, obs_rms, episodes, seed=seed)
                writer.writerow([m, fr, round(returns.mean(), 2), round(returns.std(), 2), episodes])
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", type=Path, help="run directories, or folders to search for them")
    p.add_argument("--mass-scales", type=float, nargs="+", default=DEFAULT_SCALES)
    p.add_argument("--friction-scales", type=float, nargs="+", default=DEFAULT_SCALES)
    p.add_argument("--episodes", type=int, default=10, help="episodes per grid cell")
    p.add_argument("--seed", type=int, default=123_456, help="base seed for episode resets")
    p.add_argument("--workers", type=int, default=4, help="runs evaluated in parallel")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    run_dirs = sorted({c.parent for path in args.paths for c in path.rglob("checkpoint.pt")})
    if not args.overwrite:
        run_dirs = [d for d in run_dirs if not (d / "eval_grid.csv").exists()]
    if not run_dirs:
        print("Nothing to evaluate (no checkpoints, or all done; use --overwrite).")
        return
    print(f"Evaluating {len(run_dirs)} runs on a {len(args.mass_scales)}x{len(args.friction_scales)} grid, "
          f"{args.episodes} episodes per cell")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate_run, d, args.mass_scales, args.friction_scales, args.episodes, args.seed)
                   for d in run_dirs]
        for fut in futures:
            print("  wrote", fut.result())


if __name__ == "__main__":
    main()

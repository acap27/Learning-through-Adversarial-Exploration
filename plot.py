# PROVENANCE
#   Written by: Claude (Anthropic), AI-generated 2026-11-26 at the student's
#     request. This is NOT the student's own work. See README "Authorship
#     and AI use" and THIRD_PARTY_NOTICES.md.
#   "Adapted" below means written by Claude from its knowledge of the cited
#     source, not copied from that source's repository. Line-by-line
#     similarity to the source has not been checked.
#   Adapted: none.
#   Original to this project: Claude-written boilerplate (plots and summary table).

"""Make figures and a summary table from finished runs.

Usage:
    python plot.py runs/Hopper-v5            # writes into runs/Hopper-v5/figures/

Runs are grouped by condition (the folder name, e.g. ``ppo``, ``rarl``,
``rarl_rnd_b0.5``); each seed is one sample. Outputs:

    learning_curves.png  clean evaluation return (no adversary) vs environment
                         steps; mean over seeds with a +/- 1 standard-error band.
    robustness_mass.png  return vs mass scale (averaged over friction), and
    robustness_friction.png  return vs friction scale (averaged over mass).
    heatmaps.png         mean return over the mass x friction grid, one panel
                         per condition, all on the same color scale.
    summary.csv          per condition: number of seeds, final clean eval
                         return, nominal-dynamics return, mean over the grid,
                         and worst-10%-of-cells return (a robustness measure),
                         each as mean and standard error over seeds.

Figures that need ``eval_grid.csv`` are skipped if ``evaluate.py`` has not
been run yet.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def condition_order(name: str) -> tuple:
    """Sort conditions as ppo, rarl, then bonus variants."""
    return (0 if name == "ppo" else 1 if name == "rarl" else 2, name)


def load_runs(root: Path) -> pd.DataFrame:
    """One row per run: condition, seed, run_dir."""
    rows = [{"condition": p.parent.parent.name, "seed": p.parent.name, "run_dir": p.parent}
            for p in root.rglob("progress.csv")]
    if not rows:
        raise SystemExit(f"No runs found under {root}")
    return pd.DataFrame(rows)


def sem(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def plot_learning_curves(runs: pd.DataFrame, conditions: list[str], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for cond in conditions:
        curves = []
        for run_dir in runs[runs.condition == cond].run_dir:
            df = pd.read_csv(run_dir / "progress.csv").dropna(subset=["eval_return"])
            curves.append(df.set_index("env_steps")["eval_return"])
        if not curves:
            continue
        table = pd.concat(curves, axis=1).sort_index()
        table = table.interpolate(limit_area="inside")
        mean = table.mean(axis=1)
        err = table.std(axis=1, ddof=1).fillna(0) / np.sqrt(table.notna().sum(axis=1))
        ax.plot(mean.index, mean, label=f"{cond} (n={len(curves)})")
        ax.fill_between(mean.index, mean - err, mean + err, alpha=0.2)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("clean eval return (no adversary)")
    ax.set_title("Learning curves (mean ± 1 s.e. over seeds)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150)
    plt.close(fig)


def load_grids(runs: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for _, r in runs.iterrows():
        path = r.run_dir / "eval_grid.csv"
        if path.exists():
            g = pd.read_csv(path)
            g["condition"], g["seed"] = r.condition, r.seed
            frames.append(g)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def plot_robustness_line(grids: pd.DataFrame, conditions: list[str], axis: str, out_file: Path) -> None:
    other = "friction_scale" if axis == "mass_scale" else "mass_scale"
    fig, ax = plt.subplots(figsize=(6, 4))
    for cond in conditions:
        g = grids[grids.condition == cond]
        if g.empty:
            continue
        # Average over the other axis within each seed, then mean/s.e. across seeds.
        per_seed = g.groupby(["seed", axis]).mean_return.mean().unstack(axis)
        mean, err = per_seed.mean(), per_seed.apply(sem)
        ax.errorbar(mean.index, mean, yerr=err, marker="o", capsize=3, label=cond)
    ax.axvline(1.0, color="gray", ls=":", lw=1)
    ax.set_xlabel(f"{axis.replace('_', ' ')} (1.0 = training dynamics)")
    ax.set_ylabel(f"return (averaged over {other.replace('_', ' ')})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def plot_heatmaps(grids: pd.DataFrame, conditions: list[str], out: Path) -> None:
    conds = [c for c in conditions if (grids.condition == c).any()]
    vmax = grids.groupby(["condition", "mass_scale", "friction_scale"]).mean_return.mean().max()
    fig, axes = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 4), squeeze=False, layout="constrained")
    for ax, cond in zip(axes[0], conds):
        table = (grids[grids.condition == cond]
                 .groupby(["mass_scale", "friction_scale"]).mean_return.mean().unstack("friction_scale"))
        im = ax.imshow(table.values, origin="lower", cmap="viridis", vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(table.columns)), [f"{v:g}" for v in table.columns])
        ax.set_yticks(range(len(table.index)), [f"{v:g}" for v in table.index])
        ax.set_xlabel("friction scale")
        if ax is axes[0][0]:
            ax.set_ylabel("mass scale")
        ax.set_title(cond)
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                ax.text(j, i, f"{table.values[i, j]:.0f}", ha="center", va="center", fontsize=7, color="w")
    fig.colorbar(im, ax=axes[0].tolist(), label="mean return over seeds")
    fig.savefig(out / "heatmaps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def summarize(runs: pd.DataFrame, grids: pd.DataFrame, conditions: list[str], out: Path) -> pd.DataFrame:
    rows = []
    for cond in conditions:
        per_seed = []
        for _, r in runs[runs.condition == cond].iterrows():
            prog = pd.read_csv(r.run_dir / "progress.csv").dropna(subset=["eval_return"])
            entry = {"final_eval": prog.eval_return.iloc[-1] if len(prog) else np.nan}
            if not grids.empty:
                g = grids[(grids.condition == cond) & (grids.seed == r.seed)]
                if not g.empty:
                    nominal = g[(g.mass_scale == 1.0) & (g.friction_scale == 1.0)].mean_return
                    entry["nominal"] = nominal.iloc[0] if len(nominal) else np.nan
                    entry["grid_mean"] = g.mean_return.mean()
                    entry["grid_worst10pct"] = g.mean_return.quantile(0.10)
            per_seed.append(entry)
        df = pd.DataFrame(per_seed)
        row = {"condition": cond, "seeds": len(df)}
        for col in ["final_eval", "nominal", "grid_mean", "grid_worst10pct"]:
            if col in df:
                row[f"{col}_mean"] = round(df[col].mean(), 1)
                row[f"{col}_se"] = round(sem(df[col].dropna()), 1)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, help="folder holding <condition>/seed<k>/ runs, e.g. runs/Hopper-v5")
    p.add_argument("--out", type=Path, default=None, help="output folder (default: <root>/figures)")
    args = p.parse_args()
    out = args.out or args.root / "figures"
    out.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.root)
    conditions = sorted(runs.condition.unique(), key=condition_order)
    plot_learning_curves(runs, conditions, out)
    grids = load_grids(runs)
    if grids.empty:
        print("No eval_grid.csv files yet; run evaluate.py for robustness plots.")
    else:
        plot_robustness_line(grids, conditions, "mass_scale", out / "robustness_mass.png")
        plot_robustness_line(grids, conditions, "friction_scale", out / "robustness_friction.png")
        plot_heatmaps(grids, conditions, out)
    print(summarize(runs, grids, conditions, out).to_string(index=False))
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()

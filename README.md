# RARL with an exploration-driven adversary

Research question: **does giving the RARL adversary an exploration
(novelty) bonus make the protagonist more robust than standard, zero-sum RARL?**

This repository is a compact reimplementation of Robust Adversarial
Reinforcement Learning (RARL; Pinto, Davidson, Sukthankar & Gupta, ICML 2017)
on a modern stack (Gymnasium 1.0 + MuJoCo + PyTorch PPO), plus one change: the
adversary's reward can include an exploration bonus.

| Condition | Adversary | Adversary reward |
|---|---|---|
| `ppo` | none | — |
| `rarl` | external forces | `-r` (zero-sum, as in the paper) |
| `rarl_rnd_b<β>` | external forces | `-r + β · RND(s')` |

`r` is the environment's task reward, which the protagonist always receives.
`RND(s')` is a Random Network Distillation novelty score of the next state.

---

## Authorship and AI use

The course policy allows AI for project code and literature search, and
requires the final report to state how AI was used. Keep this section up to date.

**Written by Claude (Anthropic), 2026-11-26**, at the student's request:
* All code currently in this repository: `rarl/`, `train.py`, `evaluate.py`,
  `plot.py`, `scripts/run_experiment.sh`.
* This README, including the "Calibration notes" section. The choice of
  adversary force (5 N) and schedule (alternating) was made by Claude from the
  calibration runs, and the reasoning is recorded there.
* The calibration runs and the baseline experiment (PPO, RARL, RARL + RND),
  which Claude launched.

**Per-file provenance.** Every source file starts with a `PROVENANCE` header
giving the details. Summary:

| File | Written by | Adapted from | New in this project |
|---|---|---|---|
| `rarl/ppo.py` | Claude | CleanRL PPO (MIT), Gymnasium NormalizeReward (MIT), Chan et al. variance algorithm | Only the split into reusable pieces |
| `train.py` | Claude | CleanRL rollout loop (MIT); RARL Algorithm 1 | Two PPO learners in one env; the adversary reward `-r + β·bonus` |
| `rarl/envs.py` | Claude | RARL adversary design (ideas only) | Gymnasium/MuJoCo implementation; force calibration |
| `rarl/exploration.py` | Claude | RND algorithm (ideas only) | Simplifications; bonus interface |
| `evaluate.py` | Claude | RARL evaluation protocol (ideas only) | Boilerplate |
| `rarl/evaluation.py`, `plot.py`, `scripts/run_experiment.sh` | Claude | — | Boilerplate |

"Adapted" means Claude wrote the code from its knowledge of the source, not
by copying files. Line-by-line similarity was not checked. Licenses and full
citations are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Under "New in this project", the research idea (an exploration bonus on
the adversary) is the student's. Its implementation is Claude's.

**The student's work** (to be filled in by the student): the research
question; the design of the student's own adversary bonus; hypotheses;
interpretation of results; the report.

**How authorship is tracked:** the git history records it. The first commit
holds everything Claude generated. From then on, label each commit message
`[AI]` (written by Claude), `[student]` (written by the student), or
`[mixed]` (with a sentence saying who did what). `git log --oneline` then
gives an authorship record for the report.

Claude also suggested a reading list for literature search. Every citation
must be checked by the student before it is used.

---

## Setup

```bash
/usr/local/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Everything runs on CPU. On an Apple M4 Pro, one run trains at about 4,500
environment steps/s, so 1M Hopper steps takes about 4 minutes. A 2M-step run
took about 10 minutes with 10 runs going in parallel. Each run
uses one CPU thread, so you can run about one per core in parallel.

MuJoCo prints a harmless `settotalmass is deprecated` warning when a Hopper or
Walker environment is created. Set `PYTHONWARNINGS=ignore` to hide it.

## Quick start

```bash
# 1. Train (one condition, one seed)
.venv/bin/python train.py --env Hopper-v5 --seed 0 --no-adversary          # PPO
.venv/bin/python train.py --env Hopper-v5 --seed 0                         # RARL
.venv/bin/python train.py --env Hopper-v5 --seed 0 --bonus rnd --beta 0.5  # RARL + RND

# 2. Robustness evaluation over a mass x friction grid (no adversary at test time)
.venv/bin/python evaluate.py runs/Hopper-v5

# 3. Figures + summary table -> runs/Hopper-v5/figures/
.venv/bin/python plot.py runs/Hopper-v5
```

To run the whole experiment (all conditions × seeds, then evaluation and
plots), use the script:

```bash
bash scripts/run_experiment.sh
```

Settings are at the top of that script.

Every script has full `--help` text.

## Files

```
rarl/envs.py         Adversarial wrapper (external forces via MuJoCo xfrc_applied),
                     per-task adversary config, set_dynamics() for mass/friction.
rarl/ppo.py          PPO pieces: actor-critic, GAE, update step, obs/reward normalization.
rarl/exploration.py  Exploration bonuses for the adversary (RND). Add new ones here.
rarl/evaluation.py   Deterministic evaluation episodes (shared by train and evaluate).
train.py             Training for all three conditions.
evaluate.py          Mass x friction robustness grid -> eval_grid.csv per run.
plot.py              Learning curves, robustness curves, heatmaps, summary.csv.
scripts/run_experiment.sh   End-to-end experiment driver.
```

Each run writes to `runs/<env>/<condition>/seed<k>/`:

| File | Contents |
|---|---|
| `config.json` | All arguments, for reproducibility |
| `progress.csv` | One row per rollout. Column meanings are documented in `LOG_COLUMNS` in `train.py` |
| `checkpoint.pt` | Final protagonist and adversary networks plus observation statistics |
| `eval_grid.csv` | Written by `evaluate.py`: mean/std return per (mass_scale, friction_scale) |

---

## Method details

### The adversarial game (follows RARL)

* **Protagonist** μ: the usual policy, outputting joint torques and maximizing task reward `r`.
* **Adversary** ν: sees the same observation and outputs a 2D (x, z) force on
  specific bodies. The placement follows the paper: InvertedPendulum → pole,
  Hopper → foot, HalfCheetah → torso + both feet, Walker2d → both feet. An
  action of ±1 means ±`adv_max_force` newtons, held for one environment step.
* **Training** (RARL Algorithm 1): each rollout is collected with both agents
  acting. With `--schedule alternate` (the default), rollouts alternate between
  updating only μ (ν frozen) and only ν (μ frozen). `--schedule simultaneous`
  updates both on every rollout.
* **Evaluation**: the protagonist is tested **without** the adversary,
  deterministically, on scaled dynamics: `mass_scale` × the torso mass
  (pole mass for the pendulum) and `friction_scale` × all friction
  coefficients. 1.0 is the training dynamics.

### The modification: exploration bonus for the adversary

```
r_adv = -r + β · bonus(s')
```

The default bonus is RND (Burda et al., 2019). A fixed random network embeds
each state, and a second network learns to predict that embedding on visited
states. The prediction error is high for states the agents rarely visit. The
bonus is divided by a moving average of recent prediction errors, so it
averages about 1, and `β` is "bonus per unit of per-step task reward"
(Hopper's per-step reward is about 1–4). The `bonus_mean` column in
`progress.csv` should stay near 1. If it doesn't, the normalization is broken.

**Bug history:** the first baseline used an all-time running std that never
forgot the very large early errors. That shrank the bonus to about 0.02 (about 1% of
the adversary's reward) for most of training. Those runs are kept in
`runs_archive/Hopper-v5/rarl_rnd_b0.5_oldnorm/` (not in git) and must not be
reported as the RND condition.

With β > 0 the game is **no longer zero-sum**. RARL's minimax motivation then
no longer strictly applies. The hypothesis being tested is empirical: pushing
the protagonist into more diverse states may improve robustness more than
pure reward minimization does.

To add another bonus (count-based, ICM, state entropy, …), write a class with
`compute(next_obs)`, `update(next_obs)` and `state_dict()` in
`rarl/exploration.py`, register it in `BONUSES`, and pass `--bonus <name>`.

### Differences from the original RARL code

State these in any writeup:

1. **PPO instead of TRPO**: CleanRL-style PPO with the standard MuJoCo
   hyperparameters (2×64 tanh MLPs, lr 3e-4, GAE λ 0.95, 10 epochs,
   32 minibatches, clip 0.2).
2. **Gymnasium `-v5` MuJoCo tasks** instead of the 2017 `gym-adv` tasks. The
   reward functions and models differ slightly, so absolute returns are not
   comparable to the paper's.
3. **Adversary force magnitudes** were calibrated for this codebase (see
   below), not copied from the paper.
4. **Observation and reward normalization** (running statistics). Each agent
   has its own reward normalizer.
5. RND simplifications are listed in the `RNDBonus` docstring.

### Fairness of comparisons

All conditions use the same number of **environment steps**. Under
`--schedule alternate`, the RARL protagonist gets only half as many gradient
updates as PPO for the same data. A slower learning curve for RARL is
therefore expected and is not, by itself, evidence that RARL is worse.
The main comparison for this project is `rarl` vs `rarl_rnd_*`, which share
the same schedule, so it is not affected.

## Calibration notes

Before the main experiment, I needed to choose the Hopper adversary's
maximum force and the update schedule. Figures and `summary.csv` are in
[`calibration/`](calibration/).

**Setup:** Hopper-v5, 2M steps, **2 seeds** per setting, no exploration bonus.
Forces of 2 N and 5 N, each with the alternating and the simultaneous
schedule, plus a PPO baseline.

**Short runs first (400k steps, 1 seed):** forces of 10 N and 20 N stopped
the protagonist from learning (clean return about 450 at 10 N vs. about 3,300 for
PPO), so they were dropped. Hopper weighs about 16 kg (about 156 N), so 5 N is
a modest push, but it is applied to the foot, where it matters most.

| Setting | Final clean return | Mean over 5×5 grid | Worst 10% of grid |
|---|---|---|---|
| PPO | 2288 ± 1119 | 531 ± 285 | 211 ± 119 |
| RARL alternate, 2 N | 3087 ± 603 | 1018 ± 11 | 333 ± 1 |
| **RARL alternate, 5 N** | **3174 ± 215** | **1081 ± 21** | **366 ± 1** |
| RARL simultaneous, 2 N | 2809 ± 324 | 1046 ± 53 | 398 ± 49 |
| RARL simultaneous, 5 N | 3463 ± 92 | 994 ± 45 | 367 ± 19 |

(mean ± standard error over 2 seeds)

**Choice: `--schedule alternate` (faithful to the paper) and 5 N.** The four
RARL settings performed about the same. Alternate/5 N had the best grid mean,
and alternating matches the paper.

**Caveats:**
* 2 seeds is far too few to rank these settings. The table only shows that
  none of them is broken.
* One of the two PPO seeds got stuck at about 1,170 return, which drags down the
  PPO averages. RARL being "2× more robust than PPO" here is **not** a
  reliable result yet.
* The force was chosen by looking at the same robustness grid used for the
  final results. This slightly favors RARL over PPO. It does not bias RARL vs.
  RARL + bonus, which share these settings.
* **Friction sensitivity is extreme:** every policy collapses once friction
  moves 25% from nominal, while mass changes degrade it gradually. Before
  reading much into the friction axis, check whether the 0.5–1.5 range is
  sensible. `friction_scale` multiplies every geom's friction (floor and
  foot), and MuJoCo uses the larger of the two at each contact.

## Limitations of the preliminary results

* Few seeds (RARL is known to have high variance across seeds), one main task (Hopper).
* β was chosen from a small sweep, not tuned thoroughly.
* There is no control where the *protagonist* receives the exploration bonus
  instead, so a gain could come from exploration in general rather than from
  the adversary. This is the natural next experiment.

## References

* Pinto, L., Davidson, J., Sukthankar, R., & Gupta, A. (2017). Robust Adversarial Reinforcement Learning. ICML.
* Burda, Y., Edwards, H., Storkey, A., & Klimov, O. (2019). Exploration by Random Network Distillation. ICLR.
* Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
* Huang, S., et al. (2022). CleanRL: High-quality Single-file Implementations of Deep RL Algorithms. JMLR.

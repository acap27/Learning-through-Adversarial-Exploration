# Third-party notices

All code in this repository was written by Claude (Anthropic) at the student's
request (see README, "Authorship and AI use"). Parts of it are adapted from the
open-source projects below. Claude wrote the code from its knowledge of these
projects rather than copying files from them, but the adapted parts follow the
originals closely, so their licenses are reproduced here.

The license names and copyright lines were checked against the projects'
LICENSE files on 2026-11-26. The permission text below is the standard MIT
text, reproduced by Claude, not copied from CleanRL's file. The citation
details (authors, venues) are from Claude's memory and have not been checked.

---

## CleanRL

Used in: `rarl/ppo.py` (Agent, compute_gae, ppo_update) and `train.py` (rollout
loop structure, normalization, time-limit bootstrap). These are adapted from
`cleanrl/ppo_continuous_action.py`.
Source: https://github.com/vwxyzjn/cleanrl
Citation: Huang, S., Dossa, R. F. J., Ye, C., Braga, J., Chakraborty, D., Mehta, K., & Araújo, J. G. M. (2022). CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms. JMLR 23(274).

```
MIT License

Copyright (c) 2019 CleanRL developers

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Gymnasium

Used in: `rarl/ppo.py` (`RewardScaler` reimplements the idea of Gymnasium's
`NormalizeReward` wrapper). Gymnasium is also a runtime dependency (installed
from PyPI, not vendored).
Source: https://github.com/Farama-Foundation/Gymnasium
License: The MIT License. Copyright (c) 2016 OpenAI; Copyright (c) 2022 Farama
Foundation. (Same MIT permission text as above.)

---

## Algorithms and designs used without code reuse

These are cited for ideas only. No code was taken from their repositories.

* **RARL**: Pinto, L., Davidson, J., Sukthankar, R., & Gupta, A. (2017).
  Robust Adversarial Reinforcement Learning. ICML. Provides the adversary
  design, alternating training, and evaluation protocol
  (`rarl/envs.py`, `train.py`, `evaluate.py`).
* **RND**: Burda, Y., Edwards, H., Storkey, A., & Klimov, O. (2019).
  Exploration by Random Network Distillation. ICLR. Provides the
  exploration bonus (`rarl/exploration.py`).
* **PPO**: Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O.
  (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
* **Running mean/variance**: Chan, T. F., Golub, G. H., & LeVeque, R. J.
  (1979). Updating formulae and a pairwise algorithm for computing sample
  variances. Provides `RunningMeanStd` in `rarl/ppo.py`.

Students: check every citation above yourself before using it in the
report. The course policy makes you responsible for each one.

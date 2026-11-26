#!/usr/bin/env bash
# PROVENANCE
#   Written by: Claude (Anthropic), AI-generated 2026-11-26 at the student's
#     request. This is NOT the student's own work. See README "Authorship
#     and AI use" and THIRD_PARTY_NOTICES.md.
#   "Adapted" below means written by Claude from its knowledge of the cited
#     source, not copied from that source's repository. Line-by-line
#     similarity to the source has not been checked.
#   Adapted: none.
#   Original to this project: Claude-written boilerplate.
#
# End-to-end experiment: train every condition x seed in parallel, then run
# the robustness evaluation and make figures.
#
# Usage (from the repository root):
#   bash scripts/run_experiment.sh
#   SEEDS="0 1 2" BETAS="0.25 1" bash scripts/run_experiment.sh   # override settings
#
# Outputs go to $OUT/$ENV/<condition>/seed<k>/. Each run's console output is
# saved as train.log in its run directory. Runs that already have
# checkpoint.pt are skipped, so you can rerun the script after an
# interruption. Works with macOS's bash 3.2.
set -euo pipefail
cd "$(dirname "$0")/.."

# ---------------- settings ----------------
export ENV="${ENV:-Hopper-v5}"
SEEDS="${SEEDS:-0 1 2 3 4}"
export STEPS="${STEPS:-2000000}"
export FORCE="${FORCE:-}"          # adversary max force (N); empty = default from rarl/envs.py
export SCHEDULE="${SCHEDULE:-alternate}"
BETAS="${BETAS:-0.5}"              # one RARL+RND condition per beta value
JOBS="${JOBS:-12}"                 # parallel training runs (about 1 per CPU core)
export OUT="${OUT:-runs}"
export PY="${PY:-.venv/bin/python}"
# ------------------------------------------

export PYTHONWARNINGS=ignore

# Train one run. Argument: "<condition>|<seed>|<extra train.py args>"
run_one() {
  local cond seed extra dir force_arg=""
  IFS='|' read -r cond seed extra <<< "$1"
  dir="$OUT/$ENV/$cond/seed$seed"
  if [[ -f "$dir/checkpoint.pt" ]]; then
    echo "skip  $cond seed$seed (already trained)"
    return 0
  fi
  if [[ -n "$FORCE" ]]; then force_arg="--adv-max-force $FORCE"; fi
  mkdir -p "$dir"
  echo "start $cond seed$seed"
  # shellcheck disable=SC2086
  if "$PY" train.py --env "$ENV" --total-steps "$STEPS" --schedule "$SCHEDULE" --out-dir "$OUT" \
       --seed "$seed" --condition "$cond" $force_arg $extra > "$dir/train.log" 2>&1; then
    echo "done  $cond seed$seed"
  else
    echo "FAILED $cond seed$seed (see $dir/train.log)"
  fi
}
export -f run_one

jobs_file="$(mktemp)"
for seed in $SEEDS; do
  echo "ppo|$seed|--no-adversary" >> "$jobs_file"
  echo "rarl|$seed|" >> "$jobs_file"
  for beta in $BETAS; do
    echo "rarl_rnd_b${beta}|$seed|--bonus rnd --beta $beta" >> "$jobs_file"
  done
done

echo "Training $(wc -l < "$jobs_file" | tr -d ' ') runs on $ENV ($STEPS steps each, $JOBS at a time)"
xargs -P "$JOBS" -I{} bash -c 'run_one "$1"' _ {} < "$jobs_file"
rm -f "$jobs_file"

echo "Evaluating robustness grid"
"$PY" evaluate.py "$OUT/$ENV" --workers "$JOBS"

echo "Plotting"
"$PY" plot.py "$OUT/$ENV"

#!/usr/bin/env bash
# Main experiments. Evaluation seeds 200,000+. Run from the repository root:
#   bash experiments/run_all.sh python
set -e
PY="${1:-python}"
export PYTHONDONTWRITEBYTECODE=1
POMCP="pomcp:sims=300,pref=30,rollout=surrogate"

# main comparison and value of information (POMCP with and without Admin/cameras)
$PY -u experiments/evaluate.py --name main_comparison --games 2000 --workers 14 \
  --policies "task_runner+threshold:theta=0.6+rollout_vote+qmdp+$POMCP+$POMCP,info=false"

# robustness: the three impostor styles the detective does not model
for style in short_cooldown framer self_report; do
  $PY -u experiments/evaluate.py --name "style_$style" --games 1000 --workers 14 --set "style=$style" \
    --policies "task_runner+threshold:theta=0.6+rollout_vote+$POMCP"
done

# POMCP budget sweep
$PY -u experiments/evaluate.py --name pomcp_budget --games 1000 --workers 14 \
  --policies "rollout_vote+pomcp:sims=30,pref=30,rollout=surrogate+pomcp:sims=100,pref=30,rollout=surrogate+$POMCP+pomcp:sims=1000,pref=30,rollout=surrogate"
echo DONE

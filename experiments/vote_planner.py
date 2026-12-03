"""The rollout vote planner against the baselines on the evaluation seed block.
All detectives move like the task runner, so differences come from the vote.

usage: python -u experiments/vote_planner.py --games 2000 --theta 0.9 --rollouts 100 --name vote_planner
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detective.baselines import BELIEF, ContradictionCounter, ThresholdVoter
from detective.game import DEFAULTS
from detective.planners import RolloutVoter
from detective.policies import TaskRunner
from experiments.common import run_dir, save_config
from experiments.baselines import EVAL_SEED0, brier, run, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--theta", type=float, required=True, help="best threshold from the held out tuning")
    ap.add_argument("--rollouts", type=int, default=100)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--policies", default="task_runner,counter,threshold,rollout_vote")
    ap.add_argument("--name", default="vote_planner")
    args = ap.parse_args()

    d = run_dir(args.name)
    seeds = range(EVAL_SEED0, EVAL_SEED0 + args.games)
    save_config(d, experiment="vote_planner", config=DEFAULTS, particles_per_block=args.n, belief_defaults=BELIEF,
                theta=args.theta, rollouts=args.rollouts, rollout_policy="counter",
                eval_seeds=[seeds[0], seeds[-1]])
    makers = {"task_runner": TaskRunner,
              "counter": ContradictionCounter,
              "threshold": lambda: ThresholdVoter(args.theta, n=args.n),
              "rollout_vote": lambda: RolloutVoter(args.rollouts, n=args.n)}
    log = open(os.path.join(d, "log.txt"), "w")
    rows, calib, summ, secs = [], [], [], []
    for label in args.policies.split(","):
        t0 = time.perf_counter()
        made = []

        def make():
            made.append(makers[label]())
            return made[-1]
        r = run(make, seeds, calib, label)
        rows += r
        s = summarize(r)
        meet_secs = [x for p in made for x in getattr(p, "seconds", [])]
        s.update(policy=label, brier=brier([c for c in calib if c["policy"] == label]),
                 sec_per_game=(time.perf_counter() - t0) / len(r),
                 sec_per_meeting=float(np.mean(meet_secs)) if meet_secs else float("nan"))
        summ.append(s)
        line = (f"{label}: crew win {s['crew_win']:.3f} [{s['ci_lo']:.3f}, {s['ci_hi']:.3f}] | tasks "
                f"{s['tasks']} ejected {s['ejected']} kills {s['kills']} timeout {s['timeout']} | "
                f"correct {s['correct_ej']} wrong {s['wrong_ej']} | meetings {s['mean_meetings']:.2f} | "
                f"brier {s['brier']:.3f} | {s['sec_per_game']:.3f} s/game | "
                f"{s['sec_per_meeting']:.3f} s/meeting decision")
        print(line)
        log.write(line + "\n")
        log.flush()
    for fname, data in (("results.csv", rows), ("calib.csv", calib), ("summary.csv", summ)):
        if data:
            with open(os.path.join(d, fname), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    print(f"saved {d}")
    log.close()


if __name__ == "__main__":
    main()

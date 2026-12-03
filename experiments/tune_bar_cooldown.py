"""Sweep bar length and kill cooldown, report the win split for the always skip detective.

usage: python -u experiments/tune_bar_cooldown.py --games 1000 --bars 24,36,48,60 --cooldowns 3,5
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detective.game import DEFAULTS, play
from detective.policies import RandomWalker, TaskRunner
from detective.stats import wilson
from experiments.common import run_dir, save_config

POLICIES = {"random": RandomWalker, "task_runner": TaskRunner}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--bars", default="24,36,48,60")
    ap.add_argument("--cooldowns", default="3,5")
    ap.add_argument("--policy", default="task_runner")
    ap.add_argument("--name", default="tune_bar_cooldown")
    ap.add_argument("--dead_vote", default=DEFAULTS["dead_vote"])
    args = ap.parse_args()

    bars = [int(x) for x in args.bars.split(",")]
    cds = [int(x) for x in args.cooldowns.split(",")]
    d = run_dir(args.name)
    save_config(d, experiment="tune_bar_cooldown", games=args.games, seeds=[0, args.games - 1],
                policy=args.policy, bars=bars, cooldowns=cds, dead_vote=args.dead_vote,
                base_config=DEFAULTS)

    rows = []
    log = open(os.path.join(d, "log.txt"), "w")
    for b in bars:
        for c in cds:
            cfg = {**DEFAULTS, "bar_steps": b, "kill_cooldown": c, "dead_vote": args.dead_vote}
            res = [play(s, POLICIES[args.policy](), cfg).summary() for s in range(args.games)]
            n = len(res)
            by = {k: sum(r["reason"] == k for r in res) for k in ("tasks", "ejected", "kills", "timeout")}
            wins = by["tasks"] + by["ejected"]
            lo, hi = wilson(wins, n)
            row = {"bar_steps": b, "kill_cooldown": c, "games": n, "crew_win": wins / n,
                   "ci_lo": lo, "ci_hi": hi, **by,
                   "mean_ticks": sum(r["ticks"] for r in res) / n,
                   "mean_kills": sum(r["kills"] for r in res) / n,
                   "mean_meetings": sum(r["meetings"] for r in res) / n,
                   "detective_dead": sum(not r["detective_alive"] for r in res) / n}
            rows.append(row)
            s = (f"bar {b:3d} cd {c}: crew win {wins / n:.3f} [{lo:.3f}, {hi:.3f}] tasks {by['tasks']} "
                 f"ejected {by['ejected']} kills {by['kills']} timeout {by['timeout']} | ticks "
                 f"{row['mean_ticks']:.1f} kills {row['mean_kills']:.2f} meetings {row['mean_meetings']:.2f} "
                 f"det dead {row['detective_dead']:.2f}")
            print(s)
            log.write(s + "\n")
    with open(os.path.join(d, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.close()
    print(f"saved {d}")


if __name__ == "__main__":
    main()

"""Run seeded games with the simple detectives and report the win split and speed.

usage: python -u experiments/sanity.py --games 1000 --name sanity_1000 [--set bar_steps=30 ...]
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detective.game import DEFAULTS, play
from detective.policies import RandomWalker, TaskRunner
from detective.stats import wilson
from experiments.common import run_dir, save_config

POLICIES = {"random": RandomWalker, "task_runner": TaskRunner}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--policies", default="task_runner,random")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides like bar_steps=30")
    ap.add_argument("--samples", type=int, default=3, help="game logs saved per policy")
    args = ap.parse_args()

    config = {**DEFAULTS}
    for kv in args.set:
        k, v = kv.split("=")
        config[k] = type(DEFAULTS[k])(v)
    d = run_dir(args.name or f"sanity_{args.games}")
    seeds = list(range(args.seed0, args.seed0 + args.games))
    save_config(d, experiment="sanity", games=args.games, seeds=[seeds[0], seeds[-1]],
                policies=args.policies.split(","), config=config)

    rows = []
    log = open(os.path.join(d, "log.txt"), "w")

    def out(s):
        print(s)
        log.write(s + "\n")

    for name in args.policies.split(","):
        t0 = time.perf_counter()
        for s in seeds:
            g = play(s, POLICIES[name](), config, log=s - seeds[0] < args.samples)
            if g.log is not None:
                g.write_log(os.path.join(d, f"game_{name}_{s}.jsonl"))
            rows.append({"policy": name, **g.summary()})
        dt = time.perf_counter() - t0
        rs = [r for r in rows if r["policy"] == name]
        n = len(rs)
        by = {k: sum(r["reason"] == k for r in rs) for k in ("tasks", "ejected", "kills", "timeout")}
        wins = by["tasks"] + by["ejected"]
        lo, hi = wilson(wins, n)
        out(f"{name}: n={n} crew win {wins / n:.3f} [{lo:.3f}, {hi:.3f}] | tasks {by['tasks']} "
            f"ejected {by['ejected']} kills {by['kills']} timeout {by['timeout']} | "
            f"mean ticks {sum(r['ticks'] for r in rs) / n:.1f} | mean kills "
            f"{sum(r['kills'] for r in rs) / n:.2f} | mean meetings {sum(r['meetings'] for r in rs) / n:.2f} | "
            f"detective dead {sum(not r['detective_alive'] for r in rs) / n:.3f} | "
            f"{n / dt:.1f} games/s ({dt:.1f}s)")

    with open(os.path.join(d, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out(f"saved {d}")
    log.close()


if __name__ == "__main__":
    main()

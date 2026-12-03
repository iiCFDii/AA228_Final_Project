"""Paired comparison of policies run on the same seeds: difference in crew win rate with a
95% paired bootstrap interval (resampling seeds, not games of each policy separately).

usage: python experiments/paired.py runs/<run folder> [--base task_runner] [--boot 10000]
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--base", default=None, help="compare every policy to this one (default: all pairs)")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()

    wins = defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(args.run, "results.csv"))):
        wins[r["policy"]][int(r["seed"])] = r["result"] == "crew"
    pols = list(wins)
    pairs = [(a, b) for a in pols for b in pols if a < b] if args.base is None \
        else [(p, args.base) for p in pols if p != args.base]
    rng = np.random.default_rng(0)
    for a, b in pairs:
        seeds = sorted(set(wins[a]) & set(wins[b]))
        d = np.array([wins[a][s] - wins[b][s] for s in seeds], dtype=float)
        idx = rng.integers(len(d), size=(args.boot, len(d)))
        boot = d[idx].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"{a} - {b}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  ({len(d)} shared seeds)")


if __name__ == "__main__":
    main()

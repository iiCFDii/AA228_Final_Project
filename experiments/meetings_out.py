"""Meetings until the impostor is out, per policy, from a saved run.

Among games won by ejecting the impostor, `meetings` counts every meeting up to and
including the ejecting one. The mean over those games is conditional on an ejection
happening, so the share of all games with the impostor out by meeting k is printed too.

usage: python experiments/meetings_out.py runs/<run folder> [--boot 10000]
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()

    games = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(args.run, "results.csv"))):
        games[r["policy"]].append(int(r["meetings"]) if r["reason"] == "ejected" else 0)
    rng = np.random.default_rng(0)
    print("policy, games, ejected, mean meetings to ejection [95% CI], out by meeting 1 / 2 / 3")
    for pol, m in games.items():
        m = np.array(m)
        out = m[m > 0]
        by_k = " / ".join(f"{np.mean((m > 0) & (m <= k)):.3f}" for k in (1, 2, 3))
        if len(out) == 0:
            print(f"{pol}, {len(m)}, 0, -, {by_k}")
            continue
        boot = out[rng.integers(len(out), size=(args.boot, len(out)))].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"{pol}, {len(m)}, {len(out)}, {out.mean():.2f} [{lo:.2f}, {hi:.2f}], {by_k}")


if __name__ == "__main__":
    main()

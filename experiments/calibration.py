"""Calibration of the belief from a run's calib.csv: multi class Brier score per
meeting, top suspect accuracy, and a reliability table (predicted vs observed frequency in
probability bins).

usage: python experiments/calibration.py runs/<run folder> [--bins 10]
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np


def load(run):
    return list(csv.DictReader(open(os.path.join(run, "calib.csv"))))


def analyze(rows, bins=10):
    by_policy = defaultdict(list)
    for r in rows:
        by_policy[r["policy"]].append(r)
    out = {}
    for pol, rs in by_policy.items():
        meet = defaultdict(list)
        for r in rs:
            meet[(r["seed"], r["t"])].append((float(r["p"]), int(r["is_imp"])))
        brier = np.mean([sum((p - y) ** 2 for p, y in v) for v in meet.values()])
        # top suspect right; ties split the credit evenly
        top = np.mean([np.mean([y for p, y in v if p == max(q for q, _ in v)]) for v in meet.values()])
        p_true = np.mean([sum(p for p, y in v if y) for v in meet.values()])
        p = np.array([float(r["p"]) for r in rs])
        y = np.array([int(r["is_imp"]) for r in rs])
        edges = np.linspace(0, 1, bins + 1)
        k = np.minimum((p * bins).astype(int), bins - 1)
        table = [(edges[b], edges[b + 1], int((k == b).sum()),
                  float(p[k == b].mean()) if (k == b).any() else float("nan"),
                  float(y[k == b].mean()) if (k == b).any() else float("nan"))
                 for b in range(bins)]
        ece = sum(n * abs(pm - ym) for _, _, n, pm, ym in table if n) / len(p)
        out[pol] = dict(meetings=len(meet), brier=brier, top1=top, p_true=p_true, ece=ece,
                        table=table)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--bins", type=int, default=10)
    args = ap.parse_args()
    for pol, a in analyze(load(args.run), args.bins).items():
        print(f"{pol}: meetings {a['meetings']} brier {a['brier']:.3f} top1 {a['top1']:.3f} "
              f"mean P(true impostor) {a['p_true']:.3f} ECE {a['ece']:.3f}")
        for lo, hi, n, pm, ym in a["table"]:
            if n:
                print(f"   [{lo:.1f}, {hi:.1f})  n {n:5d}  predicted {pm:.3f}  observed {ym:.3f}")


if __name__ == "__main__":
    main()

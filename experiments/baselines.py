"""Tune the threshold voter on held out seeds, then evaluate the baselines on
the evaluation seed block, and record the belief at every meeting for
calibration.

usage: python -u experiments/baselines.py --games 2000 --tune_games 500 --name baselines
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detective.baselines import BELIEF, BeliefPolicy, ContradictionCounter, ThresholdVoter
from detective.game import DEFAULTS, play
from detective.policies import TaskRunner
from detective.stats import wilson
from experiments.common import run_dir, save_config

TUNE_SEED0, EVAL_SEED0 = 100_000, 200_000


def summarize(rows):
    n = len(rows)
    wins = sum(r["result"] == "crew" for r in rows)
    lo, hi = wilson(wins, n)
    return dict(games=n, crew_win=wins / n, ci_lo=lo, ci_hi=hi,
                tasks=sum(r["reason"] == "tasks" for r in rows),
                ejected=sum(r["reason"] == "ejected" for r in rows),
                kills=sum(r["reason"] == "kills" for r in rows),
                timeout=sum(r["reason"] == "timeout" for r in rows),
                correct_ej=sum(r["correct_ejections"] for r in rows),
                wrong_ej=sum(r["wrong_ejections"] for r in rows),
                mean_meetings=sum(r["meetings"] for r in rows) / n,
                mean_ticks=sum(r["ticks"] for r in rows) / n)


def run(make, seeds, calib=None, label=""):
    rows = []
    for s in seeds:
        pol = make()
        g = play(s, pol)
        rows.append({"policy": label, **g.summary()})
        if calib is not None and hasattr(pol, "votes"):
            for t, p, j in pol.votes:
                for k in range(1, 7):
                    if p[k] > 0 or k == g.impostor:
                        calib.append({"policy": label, "seed": s, "t": t, "player": k,
                                      "p": float(p[k]), "is_imp": int(k == g.impostor)})
    return rows


def brier(calib):
    """Multi class Brier score per meeting, averaged over meetings."""
    by = {}
    for c in calib:
        by.setdefault((c["seed"], c["t"]), []).append((c["p"] - c["is_imp"]) ** 2)
    return float(np.mean([sum(v) for v in by.values()])) if by else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--tune_games", type=int, default=500)
    ap.add_argument("--thetas", default="0.5,0.6,0.7,0.8,0.9,0.95,0.99")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--name", default="baselines")
    args = ap.parse_args()

    d = run_dir(args.name)
    thetas = [float(x) for x in args.thetas.split(",")]
    tune_seeds = range(TUNE_SEED0, TUNE_SEED0 + args.tune_games)
    eval_seeds = range(EVAL_SEED0, EVAL_SEED0 + args.games)
    save_config(d, experiment="baselines", config=DEFAULTS, particles_per_block=args.n,
                belief_defaults=BELIEF, thetas=thetas, tune_seeds=[tune_seeds[0], tune_seeds[-1]],
                eval_seeds=[eval_seeds[0], eval_seeds[-1]])
    log = open(os.path.join(d, "log.txt"), "w")

    def out(s):
        print(s)
        log.write(s + "\n")
        log.flush()

    # 1. tune the threshold on held out seeds
    tune = []
    for th in thetas:
        t0 = time.perf_counter()
        s = summarize(run(lambda: ThresholdVoter(th, n=args.n), tune_seeds))
        tune.append({"theta": th, **s})
        out(f"tune theta {th}: crew win {s['crew_win']:.3f} [{s['ci_lo']:.3f}, {s['ci_hi']:.3f}] "
            f"correct {s['correct_ej']} wrong {s['wrong_ej']} ({time.perf_counter() - t0:.0f}s)")
    best = max(tune, key=lambda r: r["crew_win"])["theta"]
    out(f"best theta on held out seeds: {best}")

    # 2. evaluate on the evaluation block
    policies = [("task_runner", TaskRunner),
                ("counter", ContradictionCounter),
                (f"threshold_{best}", lambda: ThresholdVoter(best, n=args.n)),
                ("belief_skip", lambda: BeliefPolicy(n=args.n))]
    rows, calib, summ = [], [], []
    for label, make in policies:
        t0 = time.perf_counter()
        r = run(make, eval_seeds, calib, label)
        rows += r
        s = summarize(r)
        cal = [c for c in calib if c["policy"] == label]
        s.update(policy=label, brier=brier(cal), sec_per_game=(time.perf_counter() - t0) / len(r))
        summ.append(s)
        out(f"{label}: crew win {s['crew_win']:.3f} [{s['ci_lo']:.3f}, {s['ci_hi']:.3f}] | tasks "
            f"{s['tasks']} ejected {s['ejected']} kills {s['kills']} timeout {s['timeout']} | correct "
            f"{s['correct_ej']} wrong {s['wrong_ej']} | meetings {s['mean_meetings']:.2f} | "
            f"brier {s['brier']:.3f} | {s['sec_per_game']:.3f} s/game")

    for fname, data in (("tune.csv", tune), ("results.csv", rows), ("calib.csv", calib),
                        ("summary.csv", summ)):
        if data:
            with open(os.path.join(d, fname), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    out(f"saved {d}")
    log.close()


if __name__ == "__main__":
    main()

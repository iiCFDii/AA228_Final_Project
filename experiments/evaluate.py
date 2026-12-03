"""Evaluate detectives on a seed block, in parallel. Used for the main comparison and the robustness and budget runs.

usage:
  python -u experiments/evaluate.py --name main_comparison --games 2000 --workers 14 \
      --policies "task_runner+counter+threshold:theta=0.9+rollout_vote+qmdp+pomcp:sims=200,depth=8" \
      [--set style=framer] [--seed0 200000] [--out /tmp/my_run]

Each policy spec is name[:key=value,...]. Results per game go to results.csv, the belief at
every vote to calib.csv, per policy summaries to summary.csv.
"""
import argparse
import csv
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detective.baselines import BELIEF, BeliefPolicy, ContradictionCounter, ThresholdVoter
from detective.game import DEFAULTS, play
from detective.planners import POMCPDetective, QMDPDetective, RolloutVoter
from detective.policies import RandomWalker, TaskRunner
from experiments.common import run_dir, save_config
from experiments.baselines import EVAL_SEED0, brier, summarize

POLICIES = {"task_runner": TaskRunner, "random": RandomWalker, "counter": ContradictionCounter,
            "belief_skip": BeliefPolicy, "threshold": ThresholdVoter, "rollout_vote": RolloutVoter,
            "qmdp": QMDPDetective, "pomcp": POMCPDetective}


def parse_spec(spec):
    name, _, args = spec.partition(":")
    kw = {}
    for kv in filter(None, args.split(",")):
        k, v = kv.split("=")
        if v.lower() in ("true", "false"):
            kw[k] = v.lower() == "true"
        else:
            for cast in (int, float, str):
                try:
                    kw[k] = cast(v)
                    break
                except ValueError:
                    pass
    return name, kw


def label(spec):
    return spec.replace(":", "_").replace(",", "_").replace("=", "")


def play_chunk(job):
    spec, seeds, config = job
    name, kw = parse_spec(spec)
    rows, calib, secs = [], [], {"meeting": [], "tick": []}
    for s in seeds:
        pol = POLICIES[name](**kw)
        g = play(s, pol, config)
        rows.append({"policy": label(spec), **g.summary()})
        for t, p, j in getattr(pol, "votes", []):
            for k in range(1, 7):
                if p[k] > 0 or k == g.impostor:
                    calib.append({"policy": label(spec), "seed": s, "t": t, "player": k,
                                  "p": float(p[k]), "is_imp": int(k == g.impostor)})
        secs["meeting"] += getattr(pol, "seconds", [])
        secs["tick"] += getattr(pol, "tick_seconds", [])
    return rows, calib, secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--seed0", type=int, default=EVAL_SEED0)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--policies", required=True, help="specs separated by '+'")
    ap.add_argument("--set", nargs="*", default=[], help="game config overrides, key=value")
    ap.add_argument("--out", default=None, help="write here instead of a dated runs/ folder (smoke tests)")
    args = ap.parse_args()

    config = dict(DEFAULTS)
    for kv in args.set:
        k, v = kv.split("=")
        config[k] = type(DEFAULTS[k])(v) if k in DEFAULTS else v
    specs = [s.strip() for s in args.policies.split("+") if s.strip()]
    seeds = list(range(args.seed0, args.seed0 + args.games))
    if args.out:
        d = args.out
        os.makedirs(d, exist_ok=False)
    else:
        d = run_dir(args.name)
    save_config(d, experiment="evaluate", config=config, policies=specs, belief_defaults=BELIEF,
                seeds=[seeds[0], seeds[-1]], workers=args.workers)
    log = open(os.path.join(d, "log.txt"), "w")
    rows, calib, summ = [], [], []
    chunks = [seeds[i::args.workers * 4] for i in range(args.workers * 4)]
    with mp.Pool(args.workers) as pool:
        for spec in specs:
            t0 = time.perf_counter()
            out = pool.map(play_chunk, [(spec, c, config) for c in chunks if c])
            r = sorted([x for o in out for x in o[0]], key=lambda x: x["seed"])
            c = [x for o in out for x in o[1]]
            meet = [x for o in out for x in o[2]["meeting"]]
            tick = [x for o in out for x in o[2]["tick"]]
            rows += r
            calib += c
            s = summarize(r)
            s.update(policy=label(spec), brier=brier(c), wall_seconds=time.perf_counter() - t0,
                     sec_per_meeting=float(np.mean(meet)) if meet else float("nan"),
                     sec_per_tick=float(np.mean(tick)) if tick else float("nan"))
            summ.append(s)
            line = (f"{label(spec)}: crew win {s['crew_win']:.3f} [{s['ci_lo']:.3f}, {s['ci_hi']:.3f}] | "
                    f"tasks {s['tasks']} ejected {s['ejected']} kills {s['kills']} timeout {s['timeout']} | "
                    f"correct {s['correct_ej']} wrong {s['wrong_ej']} | meetings {s['mean_meetings']:.2f} | "
                    f"brier {s['brier']:.3f} | s/meeting {s['sec_per_meeting']:.3f} s/tick "
                    f"{s['sec_per_tick']:.3f} | wall {s['wall_seconds']:.0f}s")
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

"""Why the particle filter resamples each player on its own. With kills off the exact per
player filter is the right answer, so both particle filters are compared against it on the
same games: total variation of the room marginals, averaged over the six other players, at
every tick up to tick 30.

  joint      weights whole particles by every sighting at once (the plain particle filter)
  factored   resamples each player's columns on their own (the filter the detective uses)

usage: python -u experiments/joint_vs_factored.py --seeds 12 --particles 2000,8000
"""
import argparse
import csv
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detective.belief import ExactFilter, ParticleFilter
from detective.game import Game
from detective.policies import TaskRunner
from experiments.common import run_dir, save_config

KILLS_OFF = {"kill_cooldown": 10 ** 6, "bar_steps": 10 ** 6, "max_ticks": 60}
TICKS = 30


class JointFilter(ParticleFilter):
    """The plain particle filter: one weight per whole particle, no per player resampling."""
    def _reweight_players(self, w, w_res):
        self._reweight_joint(w.prod(1), w_res.prod(1))


class Feed(TaskRunner):
    """Task runner that passes every observation to the filters and keeps their room marginals."""
    def __init__(self, filters):
        self.filters, self.snaps = filters, []

    def reset(self, rng, cfg):
        super().reset(rng, cfg)
        for f in self.filters:
            f.reset(cfg)

    def observe(self, obs):
        super().observe(obs)
        for f in self.filters:
            f.observe(obs)
        if obs["t"] > 0:
            self.snaps.append([f.room_marginals() for f in self.filters])


def one(job):
    seed, n = job
    pol = Feed([ExactFilter(), JointFilter(n=n, seed=seed), ParticleFilter(n=n, seed=seed)])
    g = Game(seed, pol, KILLS_OFF)
    while g.result is None and g.t < TICKS:
        g.step()
    rows = []
    for t, (ex, jo, fa) in enumerate(pol.snaps, 1):
        for name, m in (("joint", jo), ("factored", fa)):
            rows.append((seed, n, t, name, 0.5 * np.abs(ex[1:] - m[1:]).sum(1).mean()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--particles", default="2000,8000")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--name", default="joint_vs_factored")
    args = ap.parse_args()
    ns = [int(x) for x in args.particles.split(",")]
    jobs = [(s, n) for n in ns for s in range(args.seeds)]
    d = run_dir(args.name)
    save_config(d, experiment="joint_vs_factored", seeds=[0, args.seeds - 1], particles=ns,
                ticks=TICKS, config=KILLS_OFF, eps=1e-3)
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        rows = [r for res in pool.map(one, jobs) for r in res]
    with open(os.path.join(d, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "particles", "tick", "filter", "tv_rooms"])
        w.writerows(rows)
    with open(os.path.join(d, "log.txt"), "w") as f:
        for n in ns:
            for name in ("joint", "factored"):
                tv = np.array([[r[4] for r in rows if r[1] == n and r[3] == name and r[2] == t]
                               for t in range(1, TICKS + 1)])
                line = (f"{name} n={n}: mean TV at tick 10 {tv[9].mean():.3f}, tick 20 "
                        f"{tv[19].mean():.3f}, tick 30 {tv[29].mean():.3f}")
                print(line)
                f.write(line + "\n")
        f.write(f"wall {time.time() - t0:.0f}s\n")
    print("saved", d)


if __name__ == "__main__":
    main()

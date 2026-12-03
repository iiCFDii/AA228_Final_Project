"""How much two copies of the particle filter disagree when they see the same game, and where
that noise comes from. Each variant runs as two filters with different seeds fed identical
observations; the total variation between their posteriors is recorded at every meeting.

  particle            claims scored with room counts from the particles
  particle_meeting    the same, with every identity update except the meeting turned off
  exact               claims scored with exact per player forward vectors (the final filter)

usage: python -u experiments/filter_noise.py --games 300 --workers 14
"""
import argparse
import csv
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detective.baselines import BELIEF, BeliefPolicy
from detective.belief import ParticleFilter
from detective.game import play
from experiments.common import run_dir, save_config

TUNE_SEED0 = 100_000      # held out block, never used for reported results


class MeetingOnly(ParticleFilter):
    """Particle filter whose identity changes only at meetings."""
    def _update_identity(self, like):
        pass


VARIANTS = {"particle": (ParticleFilter, False), "particle_meeting": (MeetingOnly, False),
            "exact": (ParticleFilter, True)}


class Twins(BeliefPolicy):
    """Never votes. Feeds every observation and meeting to two seeded copies of each variant."""
    def reset(self, rng, cfg):
        super().reset(rng, cfg)
        self.twins = {}
        for v, (cls, exact) in VARIANTS.items():
            pair = [cls(**{**BELIEF, "exact_claims": exact}, seed=s) for s in (1, 2)]
            for f in pair:
                f.reset(cfg)
            self.twins[v] = pair
        self.tv = []

    def observe(self, obs):
        super().observe(obs)
        for pair in self.twins.values():
            for f in pair:
                f.observe(obs)

    def vote(self, meeting):
        for v, (a, b) in self.twins.items():
            a.meeting(meeting)
            b.meeting(meeting)
            self.tv.append((meeting["t"], v, 0.5 * np.abs(a.posterior() - b.posterior()).sum()))
            a.after_vote(None)
            b.after_vote(None)
        return super().vote(meeting)


def one(seed):
    pol = Twins()
    play(seed, pol)
    return [(seed, t, v, tv) for t, v, tv in pol.tv]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--name", default="filter_noise")
    args = ap.parse_args()
    seeds = range(TUNE_SEED0, TUNE_SEED0 + args.games)
    d = run_dir(args.name)
    save_config(d, experiment="filter_noise", games=args.games, seeds=[seeds[0], seeds[-1]],
                belief_defaults=BELIEF, twin_seeds=[1, 2], variants=list(VARIANTS))
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        rows = [r for res in pool.map(one, seeds) for r in res]
    with open(os.path.join(d, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "t", "variant", "tv"])
        w.writerows(rows)
    with open(os.path.join(d, "log.txt"), "w") as f:
        for v in VARIANTS:
            tv = np.array([r[3] for r in rows if r[2] == v])
            line = f"{v}: mean TV {tv.mean():.3f} over {len(tv)} meetings (median {np.median(tv):.3f})"
            print(line)
            f.write(line + "\n")
        f.write(f"wall {time.time() - t0:.0f}s\n")
    print("saved", d)


if __name__ == "__main__":
    main()

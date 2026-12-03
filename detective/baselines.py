"""Baseline detectives. All of them move like the task runner and differ only in how
they vote. The task runner itself (always skip) is in policies.py."""
import numpy as np

from detective.belief import ParticleFilter
from detective.map import DIST, CAFETERIA
from detective.policies import TaskRunner


class ContradictionCounter(TaskRunner):
    """Counts claims that contradict the detective's sightings this round (its own room and
    any camera feed): a claim contradicts a sighting when the player could not have walked
    from where it was last seen to the claimed room in the ticks since, or when the detective
    was in the claimed room on the meeting tick and did not see the player. Crewmates never
    lie, so any contradiction marks the impostor. Votes the player with the most
    contradictions so far if that count is above zero and unique."""
    name = "counter"

    def reset(self, rng, cfg):
        super().reset(rng, cfg)
        self.counts = np.zeros(7, dtype=int)
        self.seen = {}              # player -> (room, tick) of the last sighting this round

    def observe(self, obs):
        super().observe(obs)
        self.last = obs
        for j in obs["others"]:
            self.seen[j] = (obs["room"], obs["t"])
        for c, ids in obs.get("cams", {}).items():
            for j in ids:
                if j != 0:
                    self.seen[j] = (c, obs["t"])

    def vote(self, meeting):
        o, t = self.last, meeting["t"]
        for j, claim in meeting["claims"].items():
            if j == 0:
                continue
            if j in self.seen:
                room, ts = self.seen[j]
                if DIST[room, claim] > t - ts:
                    self.counts[j] += 1
                    continue
            if claim == o["room"] and j not in o["others"]:
                self.counts[j] += 1
        self.seen = {j: (CAFETERIA, t) for j in meeting["living"]}
        super().vote(meeting)
        living = [j for j in meeting["living"] if j != 0]
        best = max(self.counts[j] for j in living)
        top = [j for j in living if self.counts[j] == best]
        return top[0] if best > 0 and len(top) == 1 else None


BELIEF = dict(n=500, eps=0.05, temper=0.7, eps_pos=1e-3)   # particle filter settings


class BeliefPolicy(TaskRunner):
    """Task runner movement plus the particle filter. Subclasses decide the vote from the
    posterior. Keeps every posterior it voted on, for calibration."""
    name = "belief"

    def __init__(self, **belief):
        self.belief_kw = {**BELIEF, **belief}

    def reset(self, rng, cfg):
        super().reset(rng, cfg)
        self.pf = ParticleFilter(**self.belief_kw)
        self.pf.reset(cfg, rng)
        self.votes = []          # (t, posterior at the vote, choice)

    def observe(self, obs):
        super().observe(obs)
        self.pf.observe(obs)

    def belief(self):
        return [float(x) for x in self.pf.posterior()]

    def choose(self, p, meeting):
        return None

    def vote(self, meeting):
        super().vote(meeting)
        self.pf.meeting(meeting)
        p = self.pf.posterior()
        j = self.choose(p, meeting)
        self.votes.append((meeting["t"], p, j))
        self.pf.after_vote(j)
        return j


class ThresholdVoter(BeliefPolicy):
    """Ejects the top suspect when its probability reaches the threshold, else skips."""
    name = "threshold"

    def __init__(self, theta=0.8, **belief):
        super().__init__(**belief)
        self.theta = theta

    def choose(self, p, meeting):
        j = int(np.argmax(p))
        return j if p[j] >= self.theta else None
